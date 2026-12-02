"""
============================================================
自研融合与解耦模块：CAMFN + FIDM + DTCM
============================================================

论文1 CGAMNet 的零件级平替方案（第二批）：
- CAMFN (Class-Adaptive Modal Fusion Network) → 替代 CGGM
- FIDM (Feature Invariance Decoupling Module) → 替代 GRL
- DTCM (Dual-Task Classification Module)     → 替代 Classifiers

设计原则：模拟成熟模块功能，每个零件的数学公式和结构自主设计。

依赖：torch >= 1.12
运行：python cgcam_modules.py
============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#  第一部分：CAMFN — 类别自适应模态融合网络（替代 CGGM）
# ============================================================

class TriPathInteractiveGating(nn.Module):
    """
    三路交互门控 (Tri-Path Interactive Gating, TPIG)
    ─────────────────────────────────────────────────
    替代：CGGM 的标准门控 g = σ(W₂·ReLU(W₁·[v;u]+b₁)+b₂)

    差异：
    - 原版只拼接 [v;u] 两路输入
    - 本模块额外加入 v⊙u 交互项，形成三路独立加权：
        h = W_v·v + W_u·u + W_i·(v⊙u) + b₁
        g = σ(W₂ · GELU(h) + b₂)
    - 三路独立权重矩阵让模型分别控制视觉独有、文本独有、模态交互信息

    数学表达：
        interact = v ⊙ u
        h = W_v·v + W_u·u + W_i·interact + b₁
        gate = σ(W₂ · GELU(h) + b₂)
        fused = gate ⊙ v + (1-gate) ⊙ u
    """
    def __init__(self, dim, hidden_dim):
        super().__init__()
        # 三路独立权重
        self.w_v = nn.Linear(dim, hidden_dim, bias=False)
        self.w_u = nn.Linear(dim, hidden_dim, bias=False)
        self.w_i = nn.Linear(dim, hidden_dim, bias=False)
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))

        self.w2 = nn.Linear(hidden_dim, dim)
        self.b2 = nn.Parameter(torch.zeros(dim))

    def forward(self, v, u):
        """
        Args:
            v: [B, dim] 视觉特征
            u: [B, dim] 文本特征
        Returns:
            gate: [B, dim] 门控权重
            fused: [B, dim] 融合特征
        """
        interact = v * u                                          # 模态交互
        h = self.w_v(v) + self.w_u(u) + self.w_i(interact) + self.b1
        gate = torch.sigmoid(self.w2(F.gelu(h)) + self.b2)
        fused = gate * v + (1 - gate) * u
        return gate, fused


class PrototypeGuidedRefinement(nn.Module):
    """
    原型引导精化 (Prototype-guided Refinement, PGR)
    ──────────────────────────────────────────────
    新增组件：显式维护类别原型，使"类引导"从隐式变为显式。

    原版CGGM的"类引导"是训练过程中不同类别loss自然形成的隐式效果。
    本模块显式维护K个可学习类别原型，融合后特征向匹配的类别原型靠拢。

    数学表达：
        sim = Normalize(fused) · Normalize(P)ᵀ / τ
        w = softmax(sim)                          # 各类别归属概率
        refined = fused + α · (w · P - fused)
    其中 P ∈ R^{K×d} 为可学习类别原型，τ为温度参数，α为可学习调制强度
    """
    def __init__(self, dim, num_classes=4, temperature=1.0):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.temperature = nn.Parameter(torch.tensor(temperature))
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, fused):
        """
        Args:
            fused: [B, dim]
        Returns:
            refined: [B, dim] 精化后的特征
            proto_weights: [B, K] 类别归属概率（可用于辅助loss）
        """
        f_norm = F.normalize(fused, dim=-1)
        p_norm = F.normalize(self.prototypes, dim=-1)

        sim = f_norm @ p_norm.t() / self.temperature.clamp(min=0.01)
        proto_weights = torch.softmax(sim, dim=-1)

        proto_match = proto_weights @ self.prototypes
        alpha = torch.sigmoid(self.alpha)
        refined = fused + alpha * (proto_match - fused)
        return refined, proto_weights


class CAMFN(nn.Module):
    """
    类别自适应模态融合网络 (Class-Adaptive Modal Fusion Network)
    =============================================================
    替代：CGGM（类引导梯度调制模块）

    总体流程：
        v, u → TPIG(三路交互门控) → fused
             → PGR(原型引导精化) → refined

    与 CGGM 的关键差异：
    1. 三路交互门控(TPIG) vs 简单concat门控
       → 独立权重分别处理视觉/文本/交互三个路径
    2. 显式类别原型调制(PGR) vs 隐式类引导
       → 可学习类别原型，类引导从隐式效果变为显式机制
    3. 独立权重路径 vs 统一MLP
    """
    def __init__(self, dim=512, hidden_dim=256, num_classes=4, use_pgr=True):
        super().__init__()
        self.use_pgr = use_pgr
        self.gating = TriPathInteractiveGating(dim, hidden_dim)
        self.refinement = PrototypeGuidedRefinement(dim, num_classes)

    def forward(self, v, u):
        """
        Args:
            v: [B, dim] 视觉特征（来自 HVENet）
            u: [B, dim] 文本特征（来自 SATENet）
        Returns:
            fused: [B, dim] 融合特征
            gate: [B, dim] 门控权重（可用于可视化模态贡献）
            proto_weights: [B, K] 类别归属概率
        """
        gate, fused = self.gating(v, u)
        if self.use_pgr:
            refined, proto_weights = self.refinement(fused)
        else:
            refined, proto_weights = fused, None
        return refined, gate, proto_weights


# ============================================================
#  第二部分：FIDM — 特征不变性解耦模块（替代 GRL）
# ============================================================

class GradReverseFunc(torch.autograd.Function):
    """梯度反转函数（底层工具，非论文创新点）"""
    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_val * grad_output, None


class ProgressiveSpeciesClassifier(nn.Module):
    """
    渐进式品种分类器
    ────────────────
    替代：GRL 后面的标准 2 层 MLP 品种分类头

    差异：3层渐进式结构 + 残差连接
        h₁ = GELU(LN(W₁·f))
        h₂ = h₁ + GELU(LN(W₂·h₁))    ← 残差跳跃
        pred = W₃·h₂

    与标准 2 层 MLP 的差异：
    - 多一个中间层 + LayerNorm
    - 残差连接保留梯度流通
    """
    def __init__(self, dim, num_species):
        super().__init__()
        mid = dim // 2
        self.layer1 = nn.Sequential(
            nn.Linear(dim, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(mid, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
        )
        self.classifier = nn.Linear(mid, num_species)

    def forward(self, x):
        h = self.layer1(x)
        h = h + self.layer2(h)          # 残差连接
        out = self.classifier(h)
        return out


class FeatureNormConstraint(nn.Module):
    """
    特征范数约束
    ────────────
    新增组件：约束特征范数不超过上限，防止对抗训练导致特征空间膨胀。

    数学表达：
        L_norm = mean(max(0, ||f_i||₂ - C)²)
    其中 C 为范数上限超参数
    """
    def __init__(self, max_norm=10.0):
        super().__init__()
        self.max_norm = max_norm

    def forward(self, f):
        norms = torch.norm(f, dim=-1)
        excess = torch.clamp(norms - self.max_norm, min=0)
        return (excess ** 2).mean()


class FIDM(nn.Module):
    """
    特征不变性解耦模块 (Feature Invariance Decoupling Module)
    ========================================================
    替代：GRL + 品种分类头

    三个自研组件：
    1. 固定对抗强度梯度反转
       λ 为固定超参数，全程不变

    2. 渐进式品种分类器（ProgressiveSpeciesClassifier）
       3层 + 残差连接，替代标准2层MLP

    3. 特征范数约束（FeatureNormConstraint）
       防止对抗训练导致特征空间膨胀

    与 GRL 的关键差异：
    1. 固定λ超参数 vs 原版随epoch变化的λ
    2. 3层渐进式分类器 + 残差 vs 2层标准MLP
    3. 额外范数约束 vs 无约束
    """
    def __init__(self, dim=512, num_species=13, lambda_val=0.05, max_norm=10.0):
        super().__init__()
        self.species_clf = ProgressiveSpeciesClassifier(dim, num_species)
        self.norm_constraint = FeatureNormConstraint(max_norm)
        self.lambda_val = lambda_val  # 固定对抗强度

    def forward(self, f):
        """
        Args:
            f: [B, dim] 融合特征
        Returns:
            species_logits: [B, num_species] 品种预测
            lambda_val: float 对抗强度（固定值）
            norm_loss: scalar 范数约束损失
        """
        # 梯度反转（固定强度）
        f_adv = GradReverseFunc.apply(f, self.lambda_val)

        # 品种预测
        species_logits = self.species_clf(f_adv)

        # 范数约束
        norm_loss = self.norm_constraint(f)

        return species_logits, self.lambda_val, norm_loss


# ============================================================
#  第三部分：DTCM — 双任务分类模块（替代 Classifiers）
# ============================================================

class ResidualStateClassifier(nn.Module):
    """
    残差状态分类器
    ──────────────
    替代：标准 MLP 状态分类头

    差异：带跳跃连接的 3 层结构
        h₁ = Dropout(LN(GELU(W₁·f)))
        h₂ = LN(GELU(W₂·h₁))
        h = h₂ + W_skip·f          ← 跳跃连接
        pred = W₃·h

    跳跃连接让原始特征信息直达分类层，缓解深层MLP的信息损失。
    """
    def __init__(self, dim, num_classes=4):
        super().__init__()
        mid = dim // 2
        self.layer1 = nn.Sequential(
            nn.Linear(dim, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Dropout(0.3)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(mid, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
        )
        self.skip = nn.Linear(dim, mid)   # 跳跃连接
        self.classifier = nn.Linear(mid, num_classes)

    def forward(self, x):
        h1 = self.layer1(x)
        h2 = self.layer2(h1)
        h = h2 + self.skip(x)             # 跳跃连接
        out = self.classifier(h)
        return out


class DTCM(nn.Module):
    """
    双任务分类模块 (Dual-Task Classification Module)
    ================================================
    替代：原论文的状态分类头 + 品种分类头

    组件：
    - 残差状态分类器（ResidualStateClassifier）
    - 品种分类由 FIDM 内部的渐进式分类器完成

    与原版分类头的差异：
    1. 3层MLP + 跳跃连接 vs 标准2层MLP
    2. 每层带LayerNorm vs 无归一化
    3. 第一层带Dropout(0.3) vs 无正则
    """
    def __init__(self, dim=512, num_classes=4):
        super().__init__()
        self.state_clf = ResidualStateClassifier(dim, num_classes)

    def forward(self, fused):
        """
        Args:
            fused: [B, dim] 融合特征
        Returns:
            state_logits: [B, num_classes] 炮制状态预测
        """
        return self.state_clf(fused)


# ============================================================
#  第四部分：完整前向流程集成测试
# ============================================================

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_camfn():
    print("=" * 60)
    print("测试 CAMFN（类别自适应模态融合网络）")
    print("=" * 60)

    model = CAMFN(dim=512, hidden_dim=256, num_classes=4)
    model.eval()

    v = torch.randn(4, 512)   # 模拟视觉特征
    u = torch.randn(4, 512)   # 模拟文本特征

    with torch.no_grad():
        fused, gate, proto_w = model(v, u)

    print(f"  视觉特征输入:   {tuple(v.shape)}")
    print(f"  文本特征输入:   {tuple(u.shape)}")
    print(f"  融合特征输出:   {tuple(fused.shape)}")
    print(f"  门控权重:       {tuple(gate.shape)}  范围[{gate.min():.3f}, {gate.max():.3f}]")
    print(f"  类别归属概率:   {tuple(proto_w.shape)}  行和={proto_w.sum(-1).mean():.4f}")
    print(f"  参数量:         {count_params(model):,} ({count_params(model)/1e6:.2f}M)")

    ok = fused.shape == (4, 512) and gate.shape == (4, 512) and proto_w.shape == (4, 4)
    print(f"  输出维度正确:   {'✓' if ok else '✗'}")
    print()
    return ok


def test_fidm():
    print("=" * 60)
    print("测试 FIDM（特征不变性解耦模块）")
    print("=" * 60)

    model = FIDM(dim=512, num_species=13, lambda_val=0.05)
    model.eval()

    f = torch.randn(4, 512, requires_grad=True)

    print(f"  固定对抗强度λ:  {model.lambda_val}")

    species_logits, lambda_val, norm_loss = model(f)

    print(f"  融合特征输入:   {tuple(f.shape)}")
    print(f"  品种预测输出:   {tuple(species_logits.shape)}")
    print(f"  当前λ值:        {lambda_val:.4f}")
    print(f"  范数约束损失:   {norm_loss.item():.4f}")
    print(f"  参数量:         {count_params(model):,} ({count_params(model)/1e6:.2f}M)")

    # 测试梯度反转
    loss = species_logits.sum()
    loss.backward()
    grad_ok = f.grad is not None
    print(f"  梯度回传:       {'✓' if grad_ok else '✗'}")
    if grad_ok:
        print(f"  梯度均值:       {f.grad.mean():.6f}（应非零）")

    ok = species_logits.shape == (4, 13) and grad_ok
    print(f"  输出维度正确:   {'✓' if ok else '✗'}")
    print()
    return ok


def test_dtcm():
    print("=" * 60)
    print("测试 DTCM（双任务分类模块）")
    print("=" * 60)

    model = DTCM(dim=512, num_classes=4)
    model.eval()

    fused = torch.randn(4, 512)

    with torch.no_grad():
        state_logits = model(fused)

    print(f"  融合特征输入:   {tuple(fused.shape)}")
    print(f"  状态预测输出:   {tuple(state_logits.shape)}")
    print(f"  参数量:         {count_params(model):,} ({count_params(model)/1e6:.2f}M)")

    ok = state_logits.shape == (4, 4)
    print(f"  输出维度正确:   {'✓' if ok else '✗'}")
    print()
    return ok


def test_full_pipeline():
    """模拟完整前向流程（不含 HVENet/SATENet，用随机特征代替）"""
    print("=" * 60)
    print("测试完整前向流程集成")
    print("=" * 60)

    B = 8

    # 模拟 HVENet/SATENet 的输出
    v = torch.randn(B, 512, requires_grad=True)
    u = torch.randn(B, 512, requires_grad=True)

    # CAMFN 融合
    camfn = CAMFN(dim=512, hidden_dim=256, num_classes=4)
    fused, gate, proto_w = camfn(v, u)
    print(f"  CAMFN 融合:     v{tuple(v.shape)} + u{tuple(u.shape)} → fused{tuple(fused.shape)} ✓")

    # DTCM 状态分类
    dtcm = DTCM(dim=512, num_classes=4)
    state_logits = dtcm(fused)
    print(f"  DTCM 状态分类:  fused{tuple(fused.shape)} → state{tuple(state_logits.shape)} ✓")

    # FIDM 品种解耦
    fidm = FIDM(dim=512, num_species=13, lambda_val=0.05)
    species_logits, lam, norm_loss = fidm(fused)
    print(f"  FIDM 品种解耦:  fused{tuple(fused.shape)} → species{tuple(species_logits.shape)} ✓")

    # 模拟损失计算
    state_labels = torch.randint(0, 4, (B,))
    species_labels = torch.randint(0, 13, (B,))

    L_state = F.cross_entropy(state_logits, state_labels)
    L_species = F.cross_entropy(species_logits, species_labels)
    L_total = L_state + L_species + 0.01 * norm_loss

    L_total.backward()

    grad_ok = v.grad is not None and v.grad.abs().sum() > 0
    print(f"  损失计算:       L_total = {L_total.item():.4f}")
    print(f"  梯度回传:       {'✓' if grad_ok else '✗'}")
    print()
    return grad_ok


if __name__ == "__main__":
    print("\n🔬 自研融合与解耦模块测试\n")

    r1 = test_camfn()
    r2 = test_fidm()
    r3 = test_dtcm()
    r4 = test_full_pipeline()

    print("=" * 60)
    if r1 and r2 and r3 and r4:
        print("✅ 全部测试通过！三个模块可以正常运行。")
    else:
        print("❌ 存在测试失败，请检查。")
    print("=" * 60)

    # 汇总
    print("\n📊 模块汇总：")
    print(f"  {'模块':<30} {'替代对象':<15} {'参数量':<10}")
    print(f"  {'-'*55}")
    camfn = CAMFN()
    fidm = FIDM()
    dtcm = DTCM()
    print(f"  {'CAMFN (类别自适应模态融合)':<26} {'CGGM':<15} {count_params(camfn)/1e6:.2f}M")
    print(f"  {'FIDM (特征不变性解耦)':<28} {'GRL':<15} {count_params(fidm)/1e6:.2f}M")
    print(f"  {'DTCM (双任务分类)':<30} {'Classifiers':<15} {count_params(dtcm)/1e6:.2f}M")
