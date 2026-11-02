def figure2():
    fig, ax = new(7.5, 7.95, 150, 159)
    ax.set_ylim(19, 178)

    # ---- (a)
    panel(ax, 1, 132, 148, 44, "(a) Inputs and frozen encoders")
    stack(ax, [XO[i] for i in ORAL_T[:2] + ORAL_N[:1]], 4, 151, 12, dx=1.8, dy=1.3)
    tag(ax, 10, 149.4, "oral · labelled", INK2, fs=5.0)
    stack(ax, [XA[i] for i in UNL[:3]], 23, 151, 12, dx=1.8, dy=1.3)
    tag(ax, 29, 149.4, "node · unlabelled", INK2, fs=5.0)
    rbox(ax, 3, 134.5, 40, 10, ec=BLUE, fc="white", lw=1.0, r=1.6, z=3)
    ax.text(23, 139.5, "$t^{+}$: “metastatic carcinoma in a lymph node”\n$t^{-}$: “benign lymphoid tissue”",
            fontsize=5.0, color=INK, style="italic", ha="center", va="center", zorder=4, linespacing=1.4)
    encoder(ax, 52, 154, 26, 16, ORANGE, "Phikon-v2", "ViT-L/16")
    encoder(ax, 52, 137, 26, 13.5, BLUE, "PLIP", "image ViT-B/32 + text")
    line(ax, [40, 46], [157, 157])
    line(ax, [46, 46], [145, 162])
    arrow(ax, (46, 162), (52, 162))
    arrow(ax, (46, 145), (52, 145))
    arrow(ax, (43, 139.5), (52, 140.5))
    emb(ax, E_P2_A[UNL[0]], 92, 160, 40, 3.6, "Oranges", n=40)
    emb(ax, E_PLIP_A[UNL[0]], 92, 147.5, 40, 3.6, "Blues", n=40)
    ax.text(92, 165.4, "$f_{\\mathrm{P2}}(x)\\in\\mathbb{R}^{1024}$  (first 40 values of a real patch)",
            fontsize=5.6, color=INK2)
    ax.text(92, 152.9, "$g(x)\\in\\mathbb{R}^{512}$, L2-normalised", fontsize=5.6, color=INK2)
    ax.text(92, 138.4, "$w_0 = t^{+} - t^{-},\\quad u = w_0/\\|w_0\\|$", fontsize=7, color=INK)
    arrow(ax, (80, 162), (91, 162))
    arrow(ax, (80, 145.5), (91, 149.3))
    arrow(ax, (80, 140), (91, 139.6))

    # ---- (b)
    panel(ax, 1, 86, 72, 43, "(b) Teacher 1: oral-refined text anchor")
    ox, oy = 8, 93
    ax.add_patch(plt.Circle((ox, oy), 0.6, fc=INK2, zorder=6))
    for (xx, yy), i, col in zip([(3.5, 106), (9.5, 113), (20, 94), (27, 95.5)],
                                ORAL_T[:2] + ORAL_N[:2], [RED, RED, GREEN, GREEN]):
        img(ax, XO[i], xx, yy, 6.5, ec=col, lw=1.2)
    tag(ax, 9.8, 123.4, "OSCC", RED, fs=4.8)
    tag(ax, 27, 92.0, "normal", GREEN, fs=4.8)
    arrow(ax, (ox, oy), (ox + 18, oy + 25), color=INK2, lw=1.1, ms=7)
    arrow(ax, (ox, oy), (ox + 24, oy + 21), color=BLUE, lw=1.6, ms=7)
    ax.plot([ox + 18, ox + 24], [oy + 25, oy + 21], color=BLUE, lw=0.9, ls=":", zorder=6)
    ax.text(ox + 19, oy + 25.5, "$w_0$", fontsize=6.4, color=INK2)
    ax.text(ox + 19.5, oy + 13.2, "$u+\\delta$", fontsize=6.4, color=BLUE)
    rbox(ax, 36, 102, 35, 22, ec=BLUE, lw=1.2, z=2)
    ax.text(53.5, 122.4, "Penalised refinement", fontsize=6.5, fontweight="bold", color=INK, ha="center",
            va="top", zorder=6)
    ax.text(53.5, 114.6, "$\\min_{\\delta,a,b}\\ \\sum_i \\ell_w\\left(y_i,\\, a\\, g_i^{\\top}(u+\\delta)+b\\right)$",
            fontsize=5.6, color=INK2, ha="center", va="center", zorder=6)
    ax.text(53.5, 109.6, "$+\\ \\lambda\\|\\delta\\|^2$", fontsize=6.0, color=INK2, ha="center", va="center",
            zorder=6)
    ax.text(53.5, 105.0, "selected: “lymphocytes” / “tumor cells”, $\\lambda = 1$", fontsize=4.8,
            color=INK2, ha="center", va="center", zorder=6)
    rbox(ax, 36, 89, 35, 10, ec=BLUE, lw=1.4, fc="#eef4fc", z=2)
    ax.text(53.5, 94, "$s_1(x) = g(x)^{\\top}(u+\\delta)$", fontsize=7, color=INK, ha="center", va="center",
            zorder=6)
    arrow(ax, (53.5, 102), (53.5, 99))

    # ---- (c)
    panel(ax, 76, 86, 73, 43, "(c) Teacher 2: domain-adversarial oral teacher")
    layer_x, sizes, labels = [82, 92, 102], [7, 5, 4], ["1024", "256", "128"]
    nodes = {}
    for li, (lx, n) in enumerate(zip(layer_x, sizes)):
        ys = np.linspace(93, 117, n)
        nodes[li] = [(lx, yy) for yy in ys]
        for q in nodes[li]:
            ax.add_patch(plt.Circle(q, 1.1, fc="white", ec=ORANGE, lw=0.9, zorder=6))
        ax.text(lx, 89.6, labels[li], fontsize=5.4, color=INK2, ha="center")
    for k in range(2):
        for q1 in nodes[k]:
            for q2 in nodes[k + 1]:
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=ORANGE, lw=0.35, alpha=0.55, zorder=5)
    ax.text(92, 121.2, "feature MLP $F$ (ReLU, dropout 0.2)", fontsize=5.6, color=INK2, ha="center")
    rbox(ax, 113, 108, 33, 10, ec=ORANGE, lw=1.2, z=2)
    ax.text(129.5, 113, "head $C$: 128 → 1\nBCE on oral labels", fontsize=5.6, color=INK, ha="center",
            va="center", zorder=6, linespacing=1.3)
    rbox(ax, 113, 94, 33, 10.5, ec=INK2, lw=1.0, z=2)
    ax.text(129.5, 99.2, "discriminator $D$: 128 → 64 → 1\noral vs lymph node", fontsize=5.6,
            color=INK, ha="center", va="center", zorder=6, linespacing=1.3)
    arrow(ax, (103.5, 110), (113, 113))
    arrow(ax, (103.5, 99), (113, 99))
    tag(ax, 108.2, 102.8, "GRL", ORANGE, fs=5.0)
    ax.text(129.5, 89.4, "$s_2(x) = C(F(f_{\\mathrm{P2}}(x)))$, 3 seeds", fontsize=5.8, color=INK, ha="center")

    # ---- (d)
    panel(ax, 1, 40, 148, 43, "(d) Co-training")
    arrow(ax, (42, 89), (42, 77.2))                                     # teacher 1 -> dual anchor
    line(ax, [129.5, 129.5, 48], [88, 80.6, 80.6])                      # teacher 2 -> dual anchor
    arrow(ax, (48, 80.6), (48, 77.2))
    rbox(ax, 4, 50, 46, 27, ec=PURPLE, lw=1.3, fc="#f6f2fb", z=2)
    ax.text(27, 75, "dual anchor $s_0 = \\frac{1}{2}[z(s_1) + z(s_2)]$", fontsize=6.0, color=INK, ha="center",
            va="top", zorder=6)
    histogram(ax, 8, 56, 38, 12)
    ax.text(8.5, 52.4, "bottom $f_r$ → 0", fontsize=5.2, color=GREEN)
    ax.text(45.5, 52.4, "top $f_r$ → 1", fontsize=5.2, color=RED, ha="right")
    for k, i in enumerate(TOP[:3]):
        img(ax, XA[i], 56 + k * 10, 66, 9, ec=RED, lw=1.4)
    for k, i in enumerate(BOT[:3]):
        img(ax, XA[i], 56 + k * 10, 55, 9, ec=GREEN, lw=1.4)
    ax.text(70.5, 76.6, "pseudo-labelled patches", fontsize=5.6, color=INK2, ha="center")
    ax.text(70.5, 51.4, "$f_r = f_0 + 0.1(r-1)$,  $f_0 = 0.1$", fontsize=5.4, color=INK2, ha="center")
    arrow(ax, (50, 63.5), (55.2, 63.5))
    for y0, col, nm, view, cm, e in ((63, ORANGE, "Student A", "Phikon-v2", "Oranges", E_P2_A),
                                     (47, BLUE, "Student B", "PLIP", "Blues", E_PLIP_A)):
        rbox(ax, 92, y0, 27, 13.5, ec=col, lw=1.2, z=2)
        ax.text(105.5, y0 + 12, nm, fontsize=6.2, fontweight="bold", color=INK, ha="center", va="top", zorder=6)
        emb(ax, e[TOP[0]], 95.5, y0 + 5.6, 20, 1.8, cm, n=30)
        ax.text(105.5, y0 + 2.6, f"{view} features · logistic reg.", fontsize=4.8, color=INK2,
                ha="center", zorder=6)
    arrow(ax, (86, 66), (92, 70))
    arrow(ax, (86, 60), (92, 54))
    rbox(ax, 124, 50, 22, 26, ec=GREEN, lw=1.3, z=2)
    ax.text(135, 74.2, "Next teacher", fontsize=6.2, fontweight="bold", color=INK, ha="center", va="top",
            zorder=6)
    ax.text(135, 62, "$T_{r+1}$ = mean of\n$z(s_0)$, $z(s_A)$, $z(s_B)$", fontsize=5.4, color=INK2,
            ha="center", va="center", zorder=6, linespacing=1.4)
    arrow(ax, (119, 70), (124, 66))
    arrow(ax, (119, 54), (124, 58))
    line(ax, [135, 135, 27, 27], [50, 44, 44, 50], color=GREEN, lw=1.2)
    arrow(ax, (27, 49.6), (27, 50), color=GREEN, lw=1.2)
    ax.text(81, 45.4, "repeat for $R = 2$ rounds  ($C = 10^{-3}$)", fontsize=5.8, color=GREEN, ha="center")

    # ---- output
    rbox(ax, 4, 21, 142, 15.5, ec=BLUE, lw=1.6, fc="#eef4fc", z=2)
    for k, i in enumerate(OUT_HI[:2] + OUT_LO[:1]):
        xx = 8 + k * 13
        img(ax, XT[i], xx, 22.5, 10)
        p = P_TEST[i]
        tag(ax, xx + 5, 34.3, f"p = {p:.2f}", RED if p >= 0.5 else GREEN, fs=4.8)
    ax.text(92, 31.5, "Output  $s(x) = \\mathrm{mean}[z(s_0), z(s_A^{(R)}), z(s_B^{(R)})]$", fontsize=7,
            color=INK, ha="center", va="center", fontweight="bold")
    ax.text(92, 25.3, "threshold: Youden-optimal point on the 500-patch validation fold → metastasis probability",
            fontsize=5.6, color=INK2, ha="center", va="center")
    line(ax, [146, 147.6, 147.6, 140], [63, 63, 38.6, 38.6])
    arrow(ax, (140, 38.6), (140, 36.6))
    save(fig, "Fig2_TACT_architecture_illustrated")


