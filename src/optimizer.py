import multiprocessing
from typing import Dict, List
import torch
from torch import (Tensor, kron, is_grad_enabled, no_grad, zeros_like,
                   preserve_format, ones_like, cat, einsum, sum, inf)
from torch.optim import Optimizer
from torch.nn.functional import pad
from math import prod
from torch.nn import Module, Linear, Conv2d, BatchNorm2d, LayerNorm

CUDA_AVAILABLE = CUDA_FUSED_AVAILABLE = FULL_FUSED_AVAILABLE = False
_IS_MAIN = (multiprocessing.current_process().name == 'MainProcess')

try:
    import ckfa_kernels
    CUDA_AVAILABLE       = hasattr(ckfa_kernels, 'fim_outer_add')
    CUDA_FUSED_AVAILABLE = hasattr(ckfa_kernels, 'fused_ema_outer_add')
    FULL_FUSED_AVAILABLE = hasattr(ckfa_kernels, 'fused_full_step')
    if _IS_MAIN:
        print('[OK] ckfa_kernels loaded')
        print(f"     fim_outer_add:       {'YES' if CUDA_AVAILABLE       else 'NO'}")
        print(f"     fused_ema_outer_add: {'YES' if CUDA_FUSED_AVAILABLE else 'NO'}")
        print(f"     fused_full_step:     {'YES' if FULL_FUSED_AVAILABLE else 'NO -- recompile'}")
except ImportError:
    if _IS_MAIN:
        print('[!] ckfa_kernels not found -- all modes fall back to original')

def smart_detect_inf(t):
    r = t.clone(); r[t == inf] = 1.; r[t == -inf] = 0.; return r

def MinMaxNormalization(t, eps=1e-6):
    t = smart_detect_inf(t)
    return t.add_(-t.min()).div_(t.max() - t.min() + eps)

def update_running_avg(new, current, gamma):
    current.mul_(gamma * 1e-1).add_(new, alpha=gamma * 1e-2)

def _extract_patches(x, kernel_size, stride, padding, groups):
    if padding[0] + padding[1] > 0:
        x = pad(x, (padding[1], padding[1], padding[0], padding[0]))
    bs, ic, h, w = x.size()
    x = x.view(bs, groups, ic // groups, h, w)
    x = x.unfold(3, kernel_size[0], stride[0]).unfold(4, kernel_size[1], stride[1])
    x = x.permute(0, 1, 3, 4, 2, 5, 6).contiguous()
    x = x.view(bs, groups, -1, ic // groups * kernel_size[0] * kernel_size[1])
    return x.view(bs, -1, x.size(2), x.size(3))

class Compute_H_D:
    @classmethod
    def __call__(cls, h, layer):
        if   isinstance(layer, Linear):      return cls.linear(h, layer)
        elif isinstance(layer, Conv2d):      return cls.conv2d(h, layer)
        elif isinstance(layer, BatchNorm2d): return cls.batchnorm2d(h, layer)
        elif isinstance(layer, LayerNorm):   return cls.layernorm(h, layer)
        else: raise NotImplementedError
    @staticmethod
    def conv2d(h, layer):
        bs = h.size(0)
        h = _extract_patches(h, layer.kernel_size, layer.stride, layer.padding, layer.groups)
        sp = h.size(2) * h.size(3); h = h.reshape(-1, h.size(-1))
        if layer.bias is not None: h = cat([h, h.new(h.size(0), 1).fill_(1)], 1)
        return einsum('ij,ij->j', h, h) / (bs * sp)
    @staticmethod
    def linear(h, layer):
        if h.dim() > 2: h = h.reshape(-1, h.shape[-1])
        bs = h.size(0)
        if layer.bias is not None: h = cat([h, h.new(h.size(0), 1).fill_(1)], 1)
        return einsum('ij,ij->j', h, h) / bs
    @staticmethod
    def batchnorm2d(h, layer):
        bs = h.size(0); sp = h.size(2) * h.size(3)
        sh = sum(h, dim=(0,2,3)).unsqueeze(1) / (sp ** 2)
        sh = cat([sh, sh.new(sh.size(0), 1).fill_(1)], 1)
        return einsum('ij,ij->j', sh, sh) / (bs ** 2)
    @staticmethod
    def layernorm(h, layer):
        dim_r = [d for d in range(h.ndim) if d != 1]; bs = h.shape[0]
        dn = prod([h.shape[d] for d in dim_r if d != 0])
        sh = sum(h, dim=dim_r).unsqueeze(1) / (dn ** 2)
        sh = cat([sh, sh.new(sh.size(0), 1).fill_(1)], 1)
        return einsum('ij,ij->j', sh, sh) / (bs ** 2)

class Compute_S_D:
    @classmethod
    def __call__(cls, s, layer):
        if   isinstance(layer, Conv2d):      return cls.conv2d(s, layer)
        elif isinstance(layer, Linear):      return cls.linear(s, layer)
        elif isinstance(layer, BatchNorm2d): return cls.batchnorm2d(s, layer)
        elif isinstance(layer, LayerNorm):   return cls.layernorm(s, layer)
        else: raise NotImplementedError
    @staticmethod
    def conv2d(s, layer):
        bs = s.shape[0]; sp = s.size(2) * s.size(3)
        s = s.transpose(1,2).transpose(2,3).reshape(-1, s.size(1))
        return einsum('ij,ij->j', s, s) / (bs * sp)
    @staticmethod
    def linear(s, layer):
        if s.dim() > 2: s = s.reshape(-1, s.shape[-1])
        return einsum('ij,ij->j', s, s) / s.size(0)
    @staticmethod
    def batchnorm2d(s, layer):
        ss = sum(s, dim=(0,2,3)); return einsum('i,i->i', ss, ss) / s.size(0)
    @staticmethod
    def layernorm(s, layer):
        ss = sum(s, dim=tuple(range(s.ndim-1))); return einsum('i,i->i', ss, ss) / s.size(0)

class AdaFisherBackBone(Optimizer):
    SUPPORTED_MODULES = ('Linear', 'Conv2d', 'BatchNorm2d', 'LayerNorm')
    def __init__(self, model, lr=1e-3, beta=0.9, Lambda=1e-3,
                 gamma=0.8, TCov=100, weight_decay=0, dist=False, fim_mode='original'):
        defaults = dict(lr=lr, beta=beta, weight_decay=weight_decay)
        self.gamma=gamma; self.Lambda=Lambda; self.model=model
        self.TCov=TCov; self.dist=dist; self.steps=0; self.fim_mode=fim_mode
        self.H_D: Dict[Module,Tensor]={}; self.S_D: Dict[Module,Tensor]={}
        self.H_D_raw: Dict[Module,Tensor]={}; self.S_D_raw: Dict[Module,Tensor]={}
        self.modules: List[Module]=[]
        self.Compute_H_D=Compute_H_D(); self.Compute_S_D=Compute_S_D()
        self._prepare_model()
        super().__init__(model.parameters(), defaults)
    def _save_input(self, module, input, output):
        if is_grad_enabled() and self.steps % self.TCov == 0:
            H_D_i = self.Compute_H_D(input[0].data, module)
            if self.steps == 0: self.H_D[module] = H_D_i.new(H_D_i.size(0)).fill_(1)
            if self.fim_mode in ('cuda_fused','full_fused'):
                self.H_D_raw[module] = MinMaxNormalization(H_D_i)
            else:
                update_running_avg(MinMaxNormalization(H_D_i), self.H_D[module], self.gamma)
    def _save_grad_output(self, module, grad_input, grad_output):
        if self.steps % self.TCov == 0:
            S_D_i = self.Compute_S_D(grad_output[0].data, module)
            if self.steps == 0: self.S_D[module] = S_D_i.new(S_D_i.size(0)).fill_(1)
            if self.fim_mode in ('cuda_fused','full_fused'):
                self.S_D_raw[module] = MinMaxNormalization(S_D_i)
            else:
                update_running_avg(MinMaxNormalization(S_D_i), self.S_D[module], self.gamma)
    def _prepare_model(self):
        for module in self.model.modules():
            if module.__class__.__name__ in self.SUPPORTED_MODULES:
                self.modules.append(module)
                module.register_forward_hook(self._save_input)
                module.register_full_backward_hook(self._save_grad_output)
    def _get_F_tilde(self, module):
        H=self.H_D[module]; S=self.S_D[module]; NS,NH=S.shape[0],H.shape[0]
        if self.fim_mode == 'original':
            F_tilde = kron(H.unsqueeze(1), S.unsqueeze(0)).t() + self.Lambda
        elif self.fim_mode == 'cuda':
            F_tilde = (ckfa_kernels.fim_outer_add(S, H, self.Lambda, 2).reshape(NS, NH)
                       if CUDA_AVAILABLE else kron(H.unsqueeze(1), S.unsqueeze(0)).t() + self.Lambda)
        elif self.fim_mode == 'cuda_fused':
            if CUDA_FUSED_AVAILABLE:
                S_raw=self.S_D_raw.get(module,S); H_raw=self.H_D_raw.get(module,H)
                out=torch.empty(NS*NH, device=S.device, dtype=torch.float32)
                ckfa_kernels.fused_ema_outer_add(S_raw, self.S_D[module], H_raw, out, self.gamma, self.Lambda)
                update_running_avg(H_raw, self.H_D[module], self.gamma)
                F_tilde = out.reshape(NS, NH)
            else:
                F_tilde = kron(H.unsqueeze(1), S.unsqueeze(0)).t() + self.Lambda
        else:
            raise ValueError(f'Unsupported mode: {self.fim_mode!r}')
        if module.bias is not None:
            return [F_tilde[:,:-1].reshape(module.weight.grad.data.size()),
                    F_tilde[:,-1:].reshape(module.bias.grad.data.size())]
        return F_tilde.reshape(module.weight.grad.data.size())
    def _check_dim(self, param, idx_module, idx_param):
        p=param[idx_param]; m=self.modules[idx_module]
        return (p.data.size()==m.weight.data.size() or
                (m.bias is not None and p.data.size()==m.bias.data.size()))

class AdaFisher(AdaFisherBackBone):
    def __init__(self, model, lr=1e-3, beta=0.9, Lambda=1e-3,
                 gamma=0.8, TCov=100, weight_decay=0, dist=False, fim_mode='original'):
        super().__init__(model, lr=lr, beta=beta, Lambda=Lambda, gamma=gamma,
                         TCov=TCov, dist=dist, weight_decay=weight_decay, fim_mode=fim_mode)
    @no_grad()
    def _step(self, hp, param, F_tilde):
        grad=param.grad; state=self.state[param]
        if len(state)==0:
            state['step']=0; state['exp_avg']=zeros_like(param, memory_format=preserve_format)
        exp_avg=state['exp_avg']; beta=hp['beta']
        state['step']+=1; bc=1-beta**state['step']
        if hp['weight_decay']!=0: grad=grad.add(param, alpha=hp['weight_decay'])
        exp_avg.mul_(beta).add_(grad, alpha=1-beta)
        param.addcdiv_(exp_avg, F_tilde, value=-(hp['lr']/bc))
    @no_grad()
    def _full_fused_step(self, hp, module, param_w, param_b=None):
        if not FULL_FUSED_AVAILABLE:
            F_tilde=self._get_F_tilde_python_fallback(module)
            if isinstance(F_tilde, list):
                self._step(hp, param_w, F_tilde[0])
                if param_b is not None: self._step(hp, param_b, F_tilde[1])
            else: self._step(hp, param_w, F_tilde)
            return
        H_raw_full=self.H_D_raw.get(module, self.H_D[module])
        S_raw=self.S_D_raw.get(module, self.S_D[module])
        H_ema_full=self.H_D[module]; S_ema=self.S_D[module]; NS=S_ema.shape[0]
        has_bias=(module.bias is not None and param_b is not None and param_b.grad is not None)
        if has_bias:
            NH=H_ema_full.shape[0]-1
            H_raw=H_raw_full[:NH].contiguous(); H_ema_w=H_ema_full[:NH].contiguous()
        else:
            NH=H_ema_full.shape[0]; H_raw=H_raw_full.contiguous(); H_ema_w=H_ema_full.contiguous()
        if param_w.grad.numel()!=NS*NH:
            F_tilde=self._get_F_tilde_python_fallback(module)
            if isinstance(F_tilde, list):
                self._step(hp, param_w, F_tilde[0])
                if param_b is not None: self._step(hp, param_b, F_tilde[1])
            else: self._step(hp, param_w, F_tilde)
            return
        state_w=self.state[param_w]
        if len(state_w)==0:
            state_w['step']=0; state_w['exp_avg']=zeros_like(param_w, memory_format=preserve_format)
        state_w['step']+=1; bc=1.0-hp['beta']**state_w['step']
        w_shape=param_w.data.shape
        w_flat=param_w.data.reshape(-1).contiguous()
        g_flat=param_w.grad.reshape(-1).contiguous()
        ea_flat=state_w['exp_avg'].reshape(-1).contiguous()
        ckfa_kernels.fused_full_step(
            H_raw.contiguous(), H_ema_w.contiguous(),
            S_raw.contiguous(), S_ema.contiguous(),
            g_flat, w_flat, ea_flat,
            self.gamma, self.Lambda, hp['beta'], hp['lr'], bc, hp['weight_decay'], NS, NH)
        param_w.data.copy_(w_flat.reshape(w_shape))
        state_w['exp_avg'].copy_(ea_flat.reshape(w_shape))
        update_running_avg(H_raw_full, H_ema_full, self.gamma)
        update_running_avg(S_raw, S_ema, self.gamma)
        if has_bias and param_b.grad is not None:
            state_b=self.state[param_b]
            if len(state_b)==0:
                state_b['step']=0; state_b['exp_avg']=zeros_like(param_b, memory_format=preserve_format)
            state_b['step']+=1; bc_b=1.0-hp['beta']**state_b['step']
            F_bias=(H_ema_full[-1]*S_ema+self.Lambda).reshape(param_b.grad.data.size())
            grad_b=param_b.grad.clone()
            if hp['weight_decay']!=0: grad_b=grad_b.add(param_b, alpha=hp['weight_decay'])
            state_b['exp_avg'].mul_(hp['beta']).add_(grad_b, alpha=1-hp['beta'])
            param_b.addcdiv_(state_b['exp_avg'], F_bias, value=-(hp['lr']/bc_b))
    def _get_F_tilde_python_fallback(self, module):
        H=self.H_D[module]; S=self.S_D[module]
        F=kron(H.unsqueeze(1), S.unsqueeze(0)).t()+self.Lambda
        if module.bias is not None:
            return [F[:,:-1].reshape(module.weight.grad.data.size()),
                    F[:,-1:].reshape(module.bias.grad.data.size())]
        return F.reshape(module.weight.grad.data.size())
    @no_grad()
    def step(self, closure=None):
        if closure is not None: raise NotImplementedError
        for group in self.param_groups:
            idx_param=idx_module=buffer_count=0
            param=group['params']
            hp={'weight_decay':group['weight_decay'],'beta':group['beta'],'lr':group['lr']}
            for _ in range(len(self.modules)):
                if param[idx_param].grad is None:
                    idx_param+=1
                    if param[idx_param].ndim>1: idx_module+=1
                    else: buffer_count+=1
                    if buffer_count==2: idx_module+=1; buffer_count=0
                    continue
                m=self.modules[idx_module]
                if self.fim_mode=='full_fused':
                    has_bias=(m.bias is not None and idx_param+1<len(param)
                              and param[idx_param+1].grad is not None)
                    self._full_fused_step(hp, m, param[idx_param],
                                          param[idx_param+1] if has_bias else None)
                    idx_module+=1; idx_param+=2 if has_bias else 1
                else:
                    if self._check_dim(param, idx_module, idx_param):
                        F_tilde=self._get_F_tilde(m); idx_module+=1
                    else: F_tilde=ones_like(param[idx_param])
                    if isinstance(F_tilde, list):
                        for fi in F_tilde: self._step(hp, param[idx_param], fi); idx_param+=1
                    else: self._step(hp, param[idx_param], F_tilde); idx_param+=1
        self.steps+=1
