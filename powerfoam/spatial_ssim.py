# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Differentiable 11 x 11 spatial SSIM for contiguous float32 RGB training images."""
import math

import torch
import triton
import triton.language as tl


_GAUSS = tuple(math.exp(-(k*k)/4.5) for k in range(-5,6))
_WEIGHTS = tuple(w/sum(_GAUSS) for w in _GAUSS)


@triton.jit
def _horizontal_moments(pred, target, out, N, ROW: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    col = i % ROW
    mx = tl.full((BLOCK,),0,tl.float32)
    my = tl.full((BLOCK,),0,tl.float32)
    xx = tl.full((BLOCK,),0,tl.float32)
    yy = tl.full((BLOCK,),0,tl.float32)
    xy = tl.full((BLOCK,),0,tl.float32)
    for k in tl.static_range(11):
        offset = (k-5)*3
        valid = (i<N) & (col+offset>=0) & (col+offset<ROW)
        x = tl.load(pred+i+offset,valid,0.)
        y = tl.load(target+i+offset,valid,0.)
        mx += W[k]*x
        my += W[k]*y
        xx += W[k]*x*x
        yy += W[k]*y*y
        xy += W[k]*x*y
    tl.store(out+i,mx,i<N)
    tl.store(out+N+i,my,i<N)
    tl.store(out+2*N+i,xx,i<N)
    tl.store(out+3*N+i,yy,i<N)
    tl.store(out+4*N+i,xy,i<N)


@triton.jit
def _vertical_score(moments, score, partial, N, ROW: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    mx = tl.full((BLOCK,),0,tl.float32)
    my = tl.full((BLOCK,),0,tl.float32)
    xx = tl.full((BLOCK,),0,tl.float32)
    yy = tl.full((BLOCK,),0,tl.float32)
    xy = tl.full((BLOCK,),0,tl.float32)
    for k in tl.static_range(11):
        j = i+(k-5)*ROW
        valid = (j>=0) & (j<N)
        mx += W[k]*tl.load(moments+j,valid,0.)
        my += W[k]*tl.load(moments+N+j,valid,0.)
        xx += W[k]*tl.load(moments+2*N+j,valid,0.)
        yy += W[k]*tl.load(moments+3*N+j,valid,0.)
        xy += W[k]*tl.load(moments+4*N+j,valid,0.)
    a = 2*mx*my+0.0001
    b = 2*(xy-mx*my)+0.0009
    c = mx*mx+my*my+0.0001
    d = (xx-mx*mx)+(yy-my*my)+0.0009
    inv = 1./(c*d)
    s = (a*b)*inv
    # Derivatives with respect to the three Gaussian means containing x.
    gm = 2*my*(b-a)*inv - 2*mx*s/c + 2*mx*s/d
    gxx = -s/d
    gxy = 2*a*inv
    tl.store(score+i,s,i<N)
    tl.store(partial+i,gm,i<N)
    tl.store(partial+N+i,gxx,i<N)
    tl.store(partial+2*N+i,gxy,i<N)


@triton.jit
def _spread(partial, out, pred, target, grad_scale, N, ROW: tl.constexpr,
            W: tl.constexpr, BLOCK: tl.constexpr, HORIZONTAL: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    g0 = tl.full((BLOCK,),0,tl.float32)
    g1 = tl.full((BLOCK,),0,tl.float32)
    g2 = tl.full((BLOCK,),0,tl.float32)
    for k in tl.static_range(11):
        if HORIZONTAL:
            j = i + (k-5)*3
            col = i%ROW+(k-5)*3
            valid = (i<N) & (col>=0) & (col<ROW)
        else:
            j = i + (k-5)*ROW
            valid = (j>=0) & (j<N)
        g0 += W[k]*tl.load(partial+j,valid,0.)
        g1 += W[k]*tl.load(partial+N+j,valid,0.)
        g2 += W[k]*tl.load(partial+2*N+j,valid,0.)
    if HORIZONTAL:
        x = tl.load(pred+i,i<N,0.)
        y = tl.load(target+i,i<N,0.)
        tl.store(out+i,(g0+2*x*g1+y*g2)*(tl.load(grad_scale)/N),i<N)
    else:
        tl.store(out+i,g0,i<N)
        tl.store(out+N+i,g1,i<N)
        tl.store(out+2*N+i,g2,i<N)


class _SpatialSSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target):
        n = pred.numel()
        row = pred.shape[1]*3
        grid = (triton.cdiv(n,256),)
        moments = pred.new_empty((5,n))
        partial = pred.new_empty((3,n))
        scores = torch.empty_like(pred)
        with torch.cuda.device(pred.device):
            _horizontal_moments[grid](pred,target,moments,n,row,_WEIGHTS,256)
            _vertical_score[grid](moments,scores,partial,n,row,_WEIGHTS,256)
        ctx.save_for_backward(pred,target,partial)
        return scores.mean()

    @staticmethod
    def backward(ctx, grad):
        pred, target, partial = ctx.saved_tensors
        n = pred.numel()
        row = pred.shape[1]*3
        grid = (triton.cdiv(n,256),)
        temp = torch.empty_like(partial)
        out = torch.empty_like(pred)
        with torch.cuda.device(pred.device):
            _spread[grid](partial,temp,pred,target,grad,n,row,_WEIGHTS,256,False)
            _spread[grid](temp,out,pred,target,grad,n,row,_WEIGHTS,256,True)
        return out,None


def training_spatial_ssim(pred, target):
    from .metrics import spatial_ssim_hwc
    if (pred.ndim != 3 or pred.shape[-1] != 3 or pred.shape != target.shape or not pred.is_cuda
        or pred.dtype != torch.float32 or target.dtype != pred.dtype or pred.device != target.device
        or not pred.numel() or target.requires_grad):
        return spatial_ssim_hwc(pred,target)
    return _SpatialSSIM.apply(pred.contiguous(),target.contiguous())
