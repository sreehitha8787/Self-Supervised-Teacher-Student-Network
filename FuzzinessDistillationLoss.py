import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

class Projector(nn.Module):
    """Small 1x1 conv projector used to align student feature channels to teacher channels."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
    def forward(self, x):
        return self.conv(x)

def spatial_attention_map(feat: torch.Tensor) -> torch.Tensor:
    # feat: (B,C,H,W) -> attention map (B,1,H,W) normalized
    attn = feat.abs().mean(1, keepdim=True)  # (B,1,H,W)
    # normalize per sample to unit sum
    b = attn.view(attn.size(0), -1)
    b_sum = b.sum(dim=1, keepdim=True).clamp(min=1e-6)
    b = b / b_sum
    return b.view_as(attn)

def normalized_shannon(probs: torch.Tensor, eps=1e-8) -> torch.Tensor:
    C = probs.size(-1)
    p = probs.clamp(min=eps)
    ent = -torch.sum(p * torch.log(p), dim=-1)
    ent = ent / (torch.log(torch.tensor(float(C), device=probs.device)))
    return ent

def normalized_quadratic(probs: torch.Tensor, eps=1e-8) -> torch.Tensor:
    C = probs.size(-1)
    sq = torch.sum(probs*probs, dim=-1)
    fq = 1.0 - sq
    denom = 1.0 - (1.0/float(C))
    return fq / (denom + eps)

class FuzzinessDistillationLoss(nn.Module):
    """
    Multi-term loss combining supervised CE, logit KD, feature MSE, attention transfer, relational KD, and fuzziness matching.
    Usage: instantiate with lists of student/teacher feature indices you will provide from hooks.
    forward(student_logits, student_feats, teacher_logits, teacher_feats, labels)
    Returns: total_loss, dict(components)
    """
    def __init__(self,
                 alpha=1.0,          # supervised CE weight
                 beta=0.2,           # initial KD weight (ramped externally or use beta_target/beta_ramp)
                 beta_target=0.8,
                 beta_ramp=20,
                 temp=2.0,
                 feat_weight=500.0,  # feature mimic weight (per-layer scaled)
                 attn_weight=1000.0, # attention transfer weight
                 fuzz_weight=1.0,    # fuzziness MSE weight
                 rel_weight=0.0,     # relational loss weight (optional)
                 fuzz_measure='shannon',
                 label_smoothing=0.0,
                 eps=1e-8,
                 device='cuda'):
        super().__init__()
        self.alpha = alpha
        self.beta = float(beta)
        self.beta_target = float(beta_target)
        self.beta_ramp = int(beta_ramp)
        self.T = float(temp)
        self.feat_w = feat_weight
        self.attn_w = attn_weight
        self.fuzz_w = fuzz_weight
        self.rel_w = rel_weight
        self.fuzz_measure = fuzz_measure
        self.eps = eps
        self.device = device
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        # projector cache (student_ch -> teacher_ch) created on-demand
        self.projectors = nn.ModuleDict()

    def _get_projector(self, s_ch:int, t_ch:int, key:str):
        # key unique for pair - stored in module dict so it moves with .to(device)
        if key in self.projectors:
            return self.projectors[key]
        proj = Projector(s_ch, t_ch)
        self.projectors[key] = proj
        return proj

    def _logit_kd(self, s_logits, t_logits):
        # KL(teacher || student) with T scaling
        s_log = F.log_softmax(s_logits / self.T, dim=-1)
        with torch.no_grad():
            t_prob = F.softmax(t_logits / self.T, dim=-1)
            t_log = torch.log(t_prob.clamp(min=self.eps))
        kl = torch.sum(t_prob * (t_log - s_log), dim=-1)  # per-sample
        return (kl.mean() * (self.T*self.T))

    def _fuzziness_index(self, probs):
        if self.fuzz_measure == 'shannon':
            return normalized_shannon(probs, eps=self.eps)
        else:
            return normalized_quadratic(probs, eps=self.eps)

    def _feature_mse(self, s_feats:List[torch.Tensor], t_feats:List[torch.Tensor]):
        # expects lists of same length in corresponding order
        losses = []
        for idx, (sf, tf) in enumerate(zip(s_feats, t_feats)):
            # sf: (B,Cs,Hs,Ws), tf: (B,Ct,Ht,Wt)
            if sf.shape[2:] != tf.shape[2:]:
                # spatial mismatch: try adaptive avg pool student to teacher spatial size
                sf_resized = F.adaptive_avg_pool2d(sf, tf.shape[2:])
            else:
                sf_resized = sf
            s_ch = sf_resized.shape[1]
            t_ch = tf.shape[1]
            key = f"p{idx}_{s_ch}->{t_ch}"
            proj = self._get_projector(s_ch, t_ch, key).to(sf.device)
            sf_proj = proj(sf_resized)
            losses.append(F.mse_loss(sf_proj, tf))
        if len(losses) == 0:
            return torch.tensor(0.0, device=s_feats[0].device if len(s_feats)>0 else self.device)
        return sum(losses) / len(losses)

    def _attn_loss(self, s_feats:List[torch.Tensor], t_feats:List[torch.Tensor]):
        losses = []
        for sf, tf in zip(s_feats, t_feats):
            # compute spatial attention maps
            sa = spatial_attention_map(sf)
            ta = spatial_attention_map(tf)
            # L2 between maps
            losses.append(F.mse_loss(sa, ta))
        if len(losses) == 0:
            return torch.tensor(0.0, device=s_feats[0].device if len(s_feats)>0 else self.device)
        return sum(losses) / len(losses)

    def _relational_loss(self, s_feats:List[torch.Tensor], t_feats:List[torch.Tensor]):
        # Simple relation: compare pairwise cosine distances of flattened pooled features
        def pooled(feat):
            # global average pool then flatten
            return F.adaptive_avg_pool2d(feat, 1).view(feat.size(0), -1)
        svec = pooled(s_feats[-1])
        tvec = pooled(t_feats[-1])
        # normalize
        s_norm = F.normalize(svec, dim=-1)
        t_norm = F.normalize(tvec, dim=-1)
        # pairwise cos sim matrices
        Ss = s_norm @ s_norm.t()
        St = t_norm @ t_norm.t()
        return F.mse_loss(Ss, St)

    def forward(self,
                student_logits: torch.Tensor,
                student_feats: Optional[List[torch.Tensor]],
                teacher_logits: Optional[torch.Tensor],
                teacher_feats: Optional[List[torch.Tensor]],
                labels: Optional[torch.Tensor],
                epoch:int=0) -> Tuple[torch.Tensor, dict]:
        device = student_logits.device
        L_task = torch.tensor(0.0, device=device)
        if labels is not None:
            L_task = self.ce(student_logits, labels)

        L_logit = torch.tensor(0.0, device=device)
        L_feat = torch.tensor(0.0, device=device)
        L_attn = torch.tensor(0.0, device=device)
        L_fuzz = torch.tensor(0.0, device=device)
        L_rel = torch.tensor(0.0, device=device)

        if teacher_logits is not None:
            # logit KD
            L_logit = self._logit_kd(student_logits, teacher_logits)

            # fuzziness: operate on soft probabilities (teacher detached)
            with torch.no_grad():
                t_soft = F.softmax(teacher_logits / self.T, dim=-1)
                t_fuzz = self._fuzziness_index(t_soft)
            s_soft = F.softmax(student_logits / self.T, dim=-1)
            s_fuzz = self._fuzziness_index(s_soft)
            L_fuzz = F.mse_loss(s_fuzz, t_fuzz)

            # feature-level and attention only if features provided
            if student_feats is not None and teacher_feats is not None and len(student_feats)>0:
                L_feat = self._feature_mse(student_feats, teacher_feats)
                L_attn = self._attn_loss(student_feats, teacher_feats)
                if self.rel_w > 0.0:
                    L_rel = self._relational_loss(student_feats, teacher_feats)

        # compute schedule for beta if ramping
        if self.beta_ramp > 0:
            if epoch <= self.beta_ramp:
                beta_eff = float(self.beta) + (float(self.beta_target) - float(self.beta)) * (epoch / float(self.beta_ramp))
            else:
                beta_eff = float(self.beta_target)
        else:
            beta_eff = float(self.beta_target) if (teacher_logits is not None and self.beta==0.0) else float(self.beta)

        total = (self.alpha * L_task) + (beta_eff * L_logit) + (self.feat_w * L_feat) + (self.attn_w * L_attn) + (self.fuzz_w * L_fuzz) + (self.rel_w * L_rel)
        comps = {
            'L_task': float(L_task.detach()) if torch.is_tensor(L_task) else L_task,
            'L_kd': float(L_logit.detach()) if torch.is_tensor(L_logit) else L_logit,
            'L_feat': float(L_feat.detach()) if torch.is_tensor(L_feat) else L_feat,
            'L_attn': float(L_attn.detach()) if torch.is_tensor(L_attn) else L_attn,
            'L_fuzz': float(L_fuzz.detach()) if torch.is_tensor(L_fuzz) else L_fuzz,
            'L_rel': float(L_rel.detach()) if torch.is_tensor(L_rel) else L_rel,
            'beta_eff': beta_eff,
            'total': float(total.detach())
        }
        return total, comps
