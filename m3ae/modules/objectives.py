import torch
import torch.nn.functional as F
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import wandb

def compute_vqa(pl_module, batch,test=False,):
    infer = pl_module.infer(batch, mask_text=False, mask_image=False)
    tea_logits = pl_module.vqa_head(infer["learnable_query"])
    stu_logits = pl_module.stu_head(infer["object_token"].detach())
    vqa_targets = torch.zeros(len(tea_logits), pl_module.hparams.config["vqa_label_size"]).to(pl_module.device)

    vqa_labels = batch["vqa_labels"]
    vqa_scores = batch["vqa_scores"]

    vqa_answer_types = torch.tensor(batch["answer_types"]).to(pl_module.device)

    for i, (_label, _score) in enumerate(zip(vqa_labels, vqa_scores)):
        for l, s in zip(_label, _score):
            vqa_targets[i, l] = s

    total_loss, teacher_loss, student_loss, wsl_loss = HDAKD(
        pl_module, tea_logits, stu_logits, vqa_targets
    )

    ret = {
        "vqa_loss": total_loss,
        "tea_logits": tea_logits,
        "stu_logits": stu_logits,
        "vqa_targets": vqa_targets,
        "vqa_labels": vqa_labels,
        "tea_scores": vqa_scores,
        "vqa_answer_types": vqa_answer_types,
    }

    if test:
        phase = "test"
    else:
        phase = "train" if pl_module.training else "val"

    total_loss = getattr(pl_module, f"{phase}_vqa_loss")(ret["vqa_loss"])
    tea_score = getattr(pl_module, f"{phase}_vqa_score")(ret["tea_logits"], ret["vqa_targets"], ret["vqa_answer_types"])
    stu_score = getattr(pl_module, f"stu_{phase}_vqa_score")(ret["stu_logits"], ret["vqa_targets"], ret["vqa_answer_types"])

    pl_module.log(f"total/{phase}/loss", total_loss)
    pl_module.log(f"tea/{phase}/loss", teacher_loss)
    pl_module.log(f"stu/{phase}/loss", student_loss)
    pl_module.log(f"wsl/{phase}/loss", wsl_loss)

    pl_module.log(f"tea/{phase}/score", tea_score)
    pl_module.log(f"stu/{phase}/score", stu_score)

    return ret

def HDAKD(pl_module, tea_logits, stu_logits, vqa_targets, epsilon=1e-7):

    temperature = pl_module.hparams.config.get("temperature", 1.0)
    beta = pl_module.hparams.config.get("beta", 3.0)
    tea_logits_kd = tea_logits.detach()

    # 1. target mask
    target_idx = vqa_targets.argmax(dim=1, keepdim=True)
    mask = torch.zeros_like(tea_logits_kd).scatter_(1, target_idx, 1.0)
    non_target_mask = 1.0 - mask

    # 2. evidence
    e_T = torch.exp(tea_logits_kd / temperature)
    e_S = torch.exp(stu_logits / temperature)

    # 3. Dirichlet params
    alpha_T = e_T + 1.0
    alpha_S = e_S + 1.0

    # 4. strength
    S_T = alpha_T.sum(dim=1, keepdim=True)
    S_S = alpha_S.sum(dim=1, keepdim=True)

    S_T_nt = (alpha_T * non_target_mask).sum(dim=1, keepdim=True)
    S_S_nt = (alpha_S * non_target_mask).sum(dim=1, keepdim=True)

    # b = e / S  (per-class)
    b_T = e_T / (S_T + epsilon)
    b_S = e_S / (S_S + epsilon)

    # u = K / S  (per-sample)
    K = tea_logits.shape[1]
    u_T = K / (S_T + epsilon)
    u_S = K / (S_S + epsilon)

    K = tea_logits.shape[1]

    pl_module.log("dekd/u_teacher", u_T.mean())
    pl_module.log("dekd/u_student", u_S.mean())

    b_teacher_sum = b_T.sum(dim=1).mean()
    b_student_sum = b_S.sum(dim=1).mean()
    pl_module.log("dekd/b_teacher_sum", b_teacher_sum)
    pl_module.log("dekd/b_student_sum", b_student_sum)
    # target logit
    tea_t_logit = (tea_logits * mask).sum(dim=1, keepdim=True)
    stu_t_logit = (stu_logits * mask).sum(dim=1, keepdim=True)

    # non-target max logit
    tea_nt_logit = tea_logits.masked_fill(mask.bool(), float("-inf")).max(dim=1, keepdim=True)[0]
    stu_nt_logit = stu_logits.masked_fill(mask.bool(), float("-inf")).max(dim=1, keepdim=True)[0]

    # gap
    tea_gap = tea_t_logit - tea_nt_logit
    stu_gap = stu_t_logit - stu_nt_logit

    # log
    pl_module.log("dekd/tea_target_logit", tea_t_logit.mean())
    pl_module.log("dekd/stu_target_logit", stu_t_logit.mean())

    pl_module.log("dekd/tea_non_target_max", tea_nt_logit.mean())
    pl_module.log("dekd/stu_non_target_max", stu_nt_logit.mean())

    pl_module.log("dekd/tea_logit_gap", tea_gap.mean())
    pl_module.log("dekd/stu_logit_gap", stu_gap.mean())

    # 5. TCKD
    p_t_T = (alpha_T * mask).sum(dim=1, keepdim=True) / S_T
    p_t_S = (alpha_S * mask).sum(dim=1, keepdim=True) / S_S

    p_nt_T = 1.0 - p_t_T
    p_nt_S = 1.0 - p_t_S

    L_TCKD = p_t_T * torch.log(p_t_T / (p_t_S + epsilon) + epsilon) + \
             p_nt_T * torch.log(p_nt_T / (p_nt_S + epsilon) + epsilon)
    L_TCKD = L_TCKD.mean()

    # 6. NCKD
    term1 = torch.lgamma(S_T_nt + epsilon) - torch.lgamma(S_S_nt + epsilon)

    term2 = (torch.lgamma(alpha_T) - torch.lgamma(alpha_S)) * non_target_mask
    term2 = term2.sum(dim=1, keepdim=True)

    term3 = (alpha_T - alpha_S) * (torch.digamma(alpha_T) - torch.digamma(S_T)) * non_target_mask
    term3 = term3.sum(dim=1, keepdim=True)

    L_NCKD = (term1 - term2 + term3).mean()

    L_DEKD = (L_TCKD + beta * L_NCKD) * temperature**2

    num_classes = vqa_targets.shape[1]

    L_BCE_T_raw = F.binary_cross_entropy_with_logits(tea_logits, vqa_targets, reduction='none')
    L_BCE_T = (L_BCE_T_raw * num_classes).mean()

    L_BCE_S_raw = F.binary_cross_entropy_with_logits(stu_logits, vqa_targets, reduction='none')
    L_BCE_S = (L_BCE_S_raw * num_classes).mean()

    r = L_BCE_S / (L_BCE_T + epsilon)
    omega = 1.0 - torch.exp(-r)

    wsl_loss = omega * L_DEKD
    total_loss = L_BCE_T + L_BCE_S + wsl_loss

    pl_module.log("dekd/omega", omega)

    return total_loss, L_BCE_T, L_BCE_S, wsl_loss