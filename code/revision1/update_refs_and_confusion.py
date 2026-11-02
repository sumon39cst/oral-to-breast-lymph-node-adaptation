"""Adds the confusion-matrix figure (new Figure 7; later figures renumbered) and rebuilds the reference list:
55 references, numbered by first citation, all from 2020 onwards except 12 original dataset/method sources.
All new references were checked against Crossref (DOI, authors, volume, pages)."""
import re
from pathlib import Path

R = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1")
P = R / "TACT_manuscript_revised.md"
m = P.read_text(encoding="utf-8")

# ------------------------------------------------------------------ figures: 8 -> 9, 7 -> 8, new 7
for a, b in (("(#fig8)", "(#fig9)"), ("{#fig8 ", "{#fig9 "), ("[Figure 8]", "[Figure 9]"), ("**Figure 8.**", "**Figure 9.**"),
             ("Fig8_error_examples", "Fig9_error_examples")):
    m = m.replace(a, b)
for a, b in (("(#fig7)", "(#fig8)"), ("{#fig7 ", "{#fig8 "), ("[Figure 7]", "[Figure 8]"), ("**Figure 7.**", "**Figure 8.**"),
             ("Fig7_validation_vs_evaluation", "Fig8_validation_vs_evaluation"), ("Figure 7b", "Figure 8b")):
    m = m.replace(a, b)

conf = """
[Figure 7](#fig7) shows the confusion matrices at the Youden threshold of the validation fold. On the evaluation pool TACT missed 1,209 of 10,067 metastatic patches (DANN 1,720) and produced 1,962 false positives among 9,933 normal patches (DANN 1,840); positive and negative predictive values were 0.819 and 0.868 (DANN 0.819 and 0.825). On the fresh split TACT missed 2,241 of 16,377 metastatic patches against 3,874 for DANN, at the cost of 166 more false positives (2,692 vs 2,526 of 16,391). The DANN-seeded control without text (C2) had almost the same matrices as TACT on both sets (Supplementary Table S8 lists all counts, including the reference).

![**Figure 7.** Confusion matrices at the threshold chosen on the validation fold (Youden point) for TACT, DANN on Phikon-v2, DANN-seeded two-view retraining without text (C2) and PLIP zero-shot classification, on the evaluation pool (top; 9,933 normal and 10,067 metastatic patches) and the fresh split (bottom; 16,391 and 16,377). Each cell gives the patch count and the percentage of its true class.](figures/Fig7_confusion_matrices.png){#fig7 width=100%}
"""
anchor = "## 4.7. Selection Stability"
assert anchor in m
m = m.replace(anchor, conf.strip() + "\n\n" + anchor, 1)

# ------------------------------------------------------------------ references
REF = {
    "bray": "Bray, F.; Laversanne, M.; Sung, H.; Ferlay, J.; Siegel, R.L.; Soerjomataram, I.; Jemal, A. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA Cancer J. Clin.* **2024**, *74*, 229–263. https://doi.org/10.3322/caac.21834",
    "chow": "Chow, L.Q.M. Head and neck cancer. *N. Engl. J. Med.* **2020**, *382*, 60–72. https://doi.org/10.1056/NEJMra1715715",
    "yang": "Yang, S.Y.; Li, S.H.; Liu, J.L.; Sun, X.Q.; Cen, Y.Y.; Ren, R.Y.; Ying, S.C.; Chen, Y.; Zhao, Z.H.; Liao, W. Histopathology-based diagnosis of oral squamous cell carcinoma using deep learning. *J. Dent. Res.* **2022**, *101*, 1321–1327. https://doi.org/10.1177/00220345221089858",
    "das": "Das, N.; Hussain, E.; Mahanta, L.B. Automated classification of cells into multiple classes in epithelial tissue of oral squamous cell carcinoma using transfer learning and convolutional neural network. *Neural Netw.* **2020**, *128*, 47–60. https://doi.org/10.1016/j.neunet.2020.05.003",
    "vanderlaak": "van der Laak, J.; Litjens, G.; Ciompi, F. Deep learning in histopathology: the path to the clinic. *Nat. Med.* **2021**, *27*, 775–784. https://doi.org/10.1038/s41591-021-01343-4",
    "echle": "Echle, A.; Rindtorff, N.T.; Brinker, T.J.; Luedde, T.; Pearson, A.T.; Kather, J.N. Deep learning in cancer pathology: a new generation of clinical biomarkers. *Br. J. Cancer* **2021**, *124*, 686–696. https://doi.org/10.1038/s41416-020-01122-x",
    "song": "Song, A.H.; Jaume, G.; Williamson, D.F.K.; Lu, M.Y.; Vaidya, A.; Miller, T.R.; Mahmood, F. Artificial intelligence for digital and computational pathology. *Nat. Rev. Bioeng.* **2023**, *1*, 930–949. https://doi.org/10.1038/s44222-023-00096-8",
    "stacke": "Stacke, K.; Eilertsen, G.; Unger, J.; Lundström, C. Measuring domain shift for deep learning in histopathology. *IEEE J. Biomed. Health Inform.* **2021**, *25*, 325–336. https://doi.org/10.1109/JBHI.2020.3032060",
    "howard": "Howard, F.M.; Dolezal, J.; Kochanny, S.; Schulte, J.; Chen, H.; Heij, L.; Huo, D.; Nanda, R.; Olopade, O.I.; Kather, J.N.; et al. The impact of site-specific digital histology signatures on deep learning model accuracy and bias. *Nat. Commun.* **2021**, *12*, 4423. https://doi.org/10.1038/s41467-021-24698-1",
    "jarkman": "Jarkman, S.; Karlberg, M.; Pocevičiūtė, M.; Bodén, A.; Bándi, P.; Litjens, G.; Lundström, C.; Treanor, D.; van der Laak, J. Generalization of deep learning in digital pathology: experience in breast cancer metastasis detection. *Cancers* **2022**, *14*, 5424. https://doi.org/10.3390/cancers14215424",
    "aubreville": "Aubreville, M.; Stathonikos, N.; Bertram, C.A.; Klopfleisch, R.; ter Hoeve, N.; Ciompi, F.; Wilm, F.; Marzahl, C.; Donovan, T.A.; Maier, A.; et al. Mitosis domain generalization in histopathology images—The MIDOG challenge. *Med. Image Anal.* **2023**, *84*, 102699. https://doi.org/10.1016/j.media.2022.102699",
    "geirhos": "Geirhos, R.; Jacobsen, J.H.; Michaelis, C.; Zemel, R.; Brendel, W.; Bethge, M.; Wichmann, F.A. Shortcut learning in deep neural networks. *Nat. Mach. Intell.* **2020**, *2*, 665–673. https://doi.org/10.1038/s42256-020-00257-z",
    "varoquaux": "Varoquaux, G.; Cheplygina, V. Machine learning for medical imaging: methodological failures and recommendations for the future. *NPJ Digit. Med.* **2022**, *5*, 48. https://doi.org/10.1038/s41746-022-00592-y",
    "paun": "Paun, L.A.; Taciuc, I.A.; Dumitru, M.; Vrinceanu, D.; Marinescu, A.; Dragomir-Serboiu, A.D.; Oancea, A.; Cirstoiu, M.M.; Costache, A. Cross-domain generalization of a CNN trained on oral and oropharyngeal squamous cell carcinoma histopathology using external validation on metastatic lymph node tissue. *Cancers* **2026**, *18*, 2752. https://doi.org/10.3390/cancers18172752",
    "sun": "Sun, B.; Feng, J.; Saenko, K. Return of frustratingly easy domain adaptation. In Proceedings of the AAAI Conference on Artificial Intelligence, Phoenix, AZ, USA, 12–17 February 2016; Volume 30. https://doi.org/10.1609/aaai.v30i1.10306",
    "tent": "Wang, D.; Shelhamer, E.; Liu, S.; Olshausen, B.; Darrell, T. Tent: Fully test-time adaptation by entropy minimization. In Proceedings of the International Conference on Learning Representations (ICLR), Virtual, 3–7 May 2021.",
    "ganin": "Ganin, Y.; Ustinova, E.; Ajakan, H.; Germain, P.; Larochelle, H.; Laviolette, F.; Marchand, M.; Lempitsky, V. Domain-adversarial training of neural networks. *J. Mach. Learn. Res.* **2016**, *17*, 1–35.",
    "liang": "Liang, J.; Hu, D.; Feng, J. Do we really need to access the source data? Source hypothesis transfer for unsupervised domain adaptation. In Proceedings of the 37th International Conference on Machine Learning (ICML), Virtual, 13–18 July 2020; PMLR 119, pp. 6028–6039.",
    "wilson": "Wilson, G.; Cook, D.J. A survey of unsupervised deep domain adaptation. *ACM Trans. Intell. Syst. Technol.* **2020**, *11*, 1–46. https://doi.org/10.1145/3400066",
    "guan": "Guan, H.; Liu, M. Domain adaptation for medical image analysis: a survey. *IEEE Trans. Biomed. Eng.* **2022**, *69*, 1173–1185. https://doi.org/10.1109/TBME.2021.3117407",
    "filiot23": "Filiot, A.; Ghermi, R.; Olivier, A.; Jacob, P.; Fidon, L.; Mac Kain, A.; Saillard, C.; Schiratti, J.B. Scaling self-supervised learning for histopathology with masked image modeling. *medRxiv* **2023**. https://doi.org/10.1101/2023.07.21.23292757",
    "filiot24": "Filiot, A.; Jacob, P.; Mac Kain, A.; Saillard, C. Phikon-v2, a large and public feature extractor for biomarker prediction. *arXiv* **2024**, arXiv:2409.09173.",
    "wangctp": "Wang, X.; Yang, S.; Zhang, J.; Wang, M.; Zhang, J.; Yang, W.; Huang, J.; Han, X. Transformer-based unsupervised contrastive learning for histopathological image classification. *Med. Image Anal.* **2022**, *81*, 102559. https://doi.org/10.1016/j.media.2022.102559",
    "gigapath": "Xu, H.; Usuyama, N.; Bagga, J.; Zhang, S.; Rao, R.; Naumann, T.; Wong, C.; Gero, Z.; González, J.; Gu, Y.; et al. A whole-slide foundation model for digital pathology from real-world data. *Nature* **2024**, *630*, 181–188. https://doi.org/10.1038/s41586-024-07441-w",
    "huang": "Huang, Z.; Bianchi, F.; Yuksekgonul, M.; Montine, T.J.; Zou, J. A visual–language foundation model for pathology image analysis using medical Twitter. *Nat. Med.* **2023**, *29*, 2307–2316. https://doi.org/10.1038/s41591-023-02504-3",
    "blum": "Blum, A.; Mitchell, T. Combining labeled and unlabeled data with co-training. In Proceedings of the Eleventh Annual Conference on Computational Learning Theory (COLT), Madison, WI, USA, 24–26 July 1998; pp. 92–100. https://doi.org/10.1145/279943.279962",
    "lee": "Lee, D.H. Pseudo-label: The simple and efficient semi-supervised learning method for deep neural networks. In Proceedings of the ICML Workshop on Challenges in Representation Learning, Atlanta, GA, USA, 2013.",
    "xie": "Xie, Q.; Luong, M.T.; Hovy, E.; Le, Q.V. Self-training with noisy student improves ImageNet classification. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 13–19 June 2020; pp. 10684–10695. https://doi.org/10.1109/CVPR42600.2020.01070",
    "arazo": "Arazo, E.; Ortego, D.; Albert, P.; O'Connor, N.E.; McGuinness, K. Pseudo-labeling and confirmation bias in deep semi-supervised learning. In Proceedings of the International Joint Conference on Neural Networks (IJCNN), Glasgow, UK, 19–24 July 2020; pp. 1–8. https://doi.org/10.1109/IJCNN48605.2020.9207304",
    "ttasurvey": "Liang, J.; He, R.; Tan, T. A comprehensive survey on test-time adaptation under distribution shifts. *Int. J. Comput. Vis.* **2025**, *133*, 31–64. https://doi.org/10.1007/s11263-024-02181-w",
    "sohn": "Sohn, K.; Berthelot, D.; Carlini, N.; Zhang, Z.; Zhang, H.; Raffel, C.A.; Cubuk, E.D.; Kurakin, A.; Li, C.L. FixMatch: Simplifying semi-supervised learning with consistency and confidence. In *Advances in Neural Information Processing Systems 33*; Curran Associates: Red Hook, NY, USA, 2020; pp. 596–608.",
    "uni": "Chen, R.J.; Ding, T.; Lu, M.Y.; Williamson, D.F.K.; Jaume, G.; Song, A.H.; Chen, B.; Zhang, A.; Shao, D.; Shaban, M.; et al. Towards a general-purpose foundation model for computational pathology. *Nat. Med.* **2024**, *30*, 850–862. https://doi.org/10.1038/s41591-024-02857-3",
    "virchow": "Vorontsov, E.; Bozkurt, A.; Casson, A.; Shaikovski, G.; Zelechowski, M.; Severson, K.; Zimmermann, E.; Hall, J.; Tenenholtz, N.; Fusi, N.; et al. A foundation model for clinical-grade computational pathology and rare cancers detection. *Nat. Med.* **2024**, *30*, 2924–2935. https://doi.org/10.1038/s41591-024-03141-0",
    "radford": "Radford, A.; Kim, J.W.; Hallacy, C.; Ramesh, A.; Goh, G.; Agarwal, S.; Sastry, G.; Askell, A.; Mishkin, P.; Clark, J.; et al. Learning transferable visual models from natural language supervision. In Proceedings of the 38th International Conference on Machine Learning (ICML), Virtual, 18–24 July 2021; PMLR 139, pp. 8748–8763.",
    "conch": "Lu, M.Y.; Chen, B.; Williamson, D.F.K.; Chen, R.J.; Liang, I.; Ding, T.; Jaume, G.; Odintsov, I.; Le, L.P.; Gerber, G.; et al. A visual-language foundation model for computational pathology. *Nat. Med.* **2024**, *30*, 863–874. https://doi.org/10.1038/s41591-024-02856-4",
    "quilt": "Ikezogwo, W.O.; Seyfioglu, M.S.; Ghezloo, F.; Geva, D.; Mohammed, F.S.; Anand, P.K.; Krishna, R.; Shapiro, L. Quilt-1M: One million image-text pairs for histopathology. In *Advances in Neural Information Processing Systems 36*; Curran Associates: Red Hook, NY, USA, 2023.",
    "pathchat": "Lu, M.Y.; Chen, B.; Williamson, D.F.K.; Chen, R.J.; Zhao, M.; Chow, A.K.; Ikemura, K.; Kim, A.; Pouli, D.; Patel, A.; et al. A multimodal generative AI copilot for human pathology. *Nature* **2024**, *634*, 466–473. https://doi.org/10.1038/s41586-024-07618-3",
    "coop": "Zhou, K.; Yang, J.; Loy, C.C.; Liu, Z. Learning to prompt for vision-language models. *Int. J. Comput. Vis.* **2022**, *130*, 2337–2348. https://doi.org/10.1007/s11263-022-01653-1",
    "cocoop": "Zhou, K.; Yang, J.; Loy, C.C.; Liu, Z. Conditional prompt learning for vision-language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), New Orleans, LA, USA, 18–24 June 2022; pp. 16795–16804. https://doi.org/10.1109/CVPR52688.2022.01631",
    "wortsman": "Wortsman, M.; Ilharco, G.; Kim, J.W.; Li, M.; Kornblith, S.; Roelofs, R.; Lopes, R.G.; Hajishirzi, H.; Farhadi, A.; Namkoong, H.; et al. Robust fine-tuning of zero-shot models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), New Orleans, LA, USA, 18–24 June 2022; pp. 7949–7961. https://doi.org/10.1109/CVPR52688.2022.00780",
    "rahman": "Rahman, T.Y.; Mahanta, L.B.; Das, A.K.; Sarma, J.D. Histopathological imaging database for oral cancer analysis. *Data Brief* **2020**, *29*, 105114. https://doi.org/10.1016/j.dib.2020.105114",
    "veeling": "Veeling, B.S.; Linmans, J.; Winkens, J.; Cohen, T.; Welling, M. Rotation equivariant CNNs for digital pathology. In *Medical Image Computing and Computer Assisted Intervention—MICCAI 2018*; Springer: Cham, Switzerland, 2018; pp. 210–218. https://doi.org/10.1007/978-3-030-00934-2_24",
    "bejnordi": "Ehteshami Bejnordi, B.; Veta, M.; van Diest, P.J.; van Ginneken, B.; Karssemeijer, N.; Litjens, G.; van der Laak, J.A.W.M.; the CAMELYON16 Consortium. Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer. *JAMA* **2017**, *318*, 2199–2210. https://doi.org/10.1001/jama.2017.14585",
    "litjens": "Litjens, G.; Bandi, P.; Ehteshami Bejnordi, B.; Geessink, O.; Balkenhol, M.; Bult, P.; Halilovic, A.; Hermsen, M.; van de Loo, R.; Vogels, R.; et al. 1399 H&E-stained sentinel lymph node sections of breast cancer patients: The CAMELYON dataset. *GigaScience* **2018**, *7*, giy065. https://doi.org/10.1093/gigascience/giy065",
    "gulrajani": "Gulrajani, I.; Lopez-Paz, D. In search of lost domain generalization. In Proceedings of the International Conference on Learning Representations (ICLR), Virtual, 3–7 May 2021.",
    "kapoor": "Kapoor, S.; Narayanan, A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* **2023**, *4*, 100804. https://doi.org/10.1016/j.patter.2023.100804",
    "kleppe": "Kleppe, A.; Skrede, O.J.; De Raedt, S.; Liestøl, K.; Kerr, D.J.; Danielsen, H.E. Designing deep learning studies in cancer diagnostics. *Nat. Rev. Cancer* **2021**, *21*, 199–211. https://doi.org/10.1038/s41568-020-00327-9",
    "collins": "Collins, G.S.; Moons, K.G.M.; Dhiman, P.; Riley, R.D.; Beam, A.L.; Van Calster, B.; Ghassemi, M.; Liu, X.; Reitsma, J.B.; van Smeden, M.; et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* **2024**, *385*, e078378. https://doi.org/10.1136/bmj-2023-078378",
    "youden": "Youden, W.J. Index for rating diagnostic tests. *Cancer* **1950**, *3*, 32–35.",
    "maierhein": "Maier-Hein, L.; Reinke, A.; Godau, P.; Tizabi, M.D.; Buettner, F.; Christodoulou, E.; Glocker, B.; Isensee, F.; Kleesiek, J.; Kozubek, M.; et al. Metrics reloaded: recommendations for image analysis validation. *Nat. Methods* **2024**, *21*, 195–212. https://doi.org/10.1038/s41592-023-02151-z",
    "holm": "Holm, S. A simple sequentially rejective multiple test procedure. *Scand. J. Stat.* **1979**, *6*, 65–70.",
    "paszke": "Paszke, A.; Gross, S.; Massa, F.; Lerer, A.; Bradbury, J.; Chanan, G.; Killeen, T.; Lin, Z.; Gimelshein, N.; Antiga, L.; et al. PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32*; Curran Associates: Red Hook, NY, USA, 2019; pp. 8024–8035.",
    "pedregosa": "Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; Prettenhofer, P.; Weiss, R.; Dubourg, V.; et al. Scikit-learn: Machine learning in Python. *J. Mach. Learn. Res.* **2011**, *12*, 2825–2830.",
    "schmidt": "Schmidt, U.; Weigert, M.; Broaddus, C.; Myers, G. Cell detection with star-convex polygons. In *Medical Image Computing and Computer Assisted Intervention—MICCAI 2018*; Springer: Cham, Switzerland, 2018; pp. 265–273. https://doi.org/10.1007/978-3-030-00934-2_30",
    "clam": "Lu, M.Y.; Williamson, D.F.K.; Chen, T.Y.; Chen, R.J.; Barbieri, M.; Mahmood, F. Data-efficient and weakly supervised computational pathology on whole-slide images. *Nat. Biomed. Eng.* **2021**, *5*, 555–570. https://doi.org/10.1038/s41551-020-00682-w",
}

# old numbering of the current manuscript -> keys (4 Tellez, 6 Zech and 9 Li are replaced)
OLD = {1: "bray", 2: "yang", 3: "stacke", 4: "howard", 5: "geirhos", 6: "varoquaux", 7: "paun", 8: "sun", 9: "tent",
       10: "ganin", 11: "liang", 12: "filiot23", 13: "filiot24", 14: "huang", 15: "blum", 16: "gulrajani", 17: "tent",
       18: "lee", 19: "sohn", 20: "uni", 21: "virchow", 22: "radford", 23: "conch", 24: "quilt", 25: "coop",
       26: "wortsman", 27: "rahman", 28: "veeling", 29: "bejnordi", 30: "litjens", 31: "youden", 32: "holm",
       33: "paszke", 34: "pedregosa", 35: "schmidt"}

body, refs_old = m.split("# References", 1)


def to_keys(match):
    out = []
    for part in match.group(1).split(","):
        part = part.strip()
        if "–" in part:
            a, b = map(int, part.split("–"))
            out += [OLD[i] for i in range(a, b + 1)]
        else:
            out.append(OLD[int(part)])
    return "[" + ",".join("@" + k for k in dict.fromkeys(out)) + "]"


body = re.sub(r"\[(\d+(?:\s*[,–]\s*\d+)*)\](?!\()", to_keys, body)

ADD = [  # (exact text in the body, replacement); new citations are inserted at the sentence they support
    ("nodal status is the strongest single predictor of outcome [@bray]", "nodal status is the strongest single predictor of outcome [@bray,@chow]"),
    ("recognises OSCC with high accuracy within a collection [@yang]", "recognises OSCC with high accuracy within a collection [@yang,@das], part of a wider shift of computational pathology towards clinical use [@vanderlaak,@echle,@song]"),
    ("degrade when the tissue, laboratory or scanner changes [@stacke,@howard]", "degrade when the tissue, laboratory or scanner changes [@stacke,@howard,@jarkman,@aubreville]"),
    ("Unsupervised domain adaptation aligns source and target representations [@sun,@tent,@ganin,@liang]", "Unsupervised domain adaptation aligns source and target representations [@sun,@tent,@ganin,@liang,@wilson,@guan]"),
    ("Pathology foundation models such as Phikon-v2 provide general-purpose features [@filiot23,@filiot24]", "Pathology foundation models such as Phikon-v2 provide general-purpose features [@filiot23,@filiot24,@wangctp,@gigapath]"),
    ("can be used to retrain a classifier on pseudo-labels [@blum,@lee]", "can be used to retrain a classifier on pseudo-labels [@blum,@lee,@xie]"),
    ("test-time entropy minimisation follows the same idea [@tent].", "test-time entropy minimisation follows the same idea [@tent,@ttasurvey]."),
    ("Most histology studies adapt between scanners or centres for the same organ;", "Most histology studies adapt between scanners or centres for the same organ [@guan,@jarkman,@aubreville];"),
    ("Self-training assigns labels to confident target samples and refits [@lee,@sohn].", "Self-training assigns labels to confident target samples and refits [@lee,@sohn,@xie]; its main risk is confirmation bias, the reinforcement of the teacher's own errors [@arazo]."),
    ("CONCH [@conch] and Quilt-1M [@quilt].", "CONCH [@conch] and Quilt-1M [@quilt], and generative pathology assistants build on such models [@pathchat]."),
    ("Prompt learning adapts the text side with few labels [@coop]", "Prompt learning adapts the text side with few labels [@coop,@cocoop]"),
    ("The method therefore uses labelled target data for model selection, and we report what the same labels achieve when used for training (Section 3.5).",
     "The method therefore uses labelled target data for model selection, and we report what the same labels achieve when used for training (Section 3.5). Selection on target data is a known source of optimistic bias [@gulrajani,@varoquaux,@kapoor]."),
    ("The evaluation pool cannot be described as untouched without qualification.", "The evaluation pool cannot be described as untouched without qualification, and transparent reporting of how test data were used is a basic requirement of diagnostic modelling studies [@kleppe,@collins]."),
    ("**Metrics.** The primary metric was AUROC.", "**Metrics.** Metrics were chosen following recent recommendations for image-analysis validation [@maierhein]. The primary metric was AUROC."),
    ("this is a cross-tissue and cross-cancer benchmark, and the clinically relevant experiment, whole slides of cervical lymph nodes from OSCC patients, could not be done with public data.",
     "this is a cross-tissue and cross-cancer benchmark, and the clinically relevant experiment, whole slides of cervical lymph nodes from OSCC patients analysed with slide-level methods [@clam,@gigapath], could not be done with public data."),
    ("the student, fitted on target embeddings, was more accurate than its teacher.", "the student, fitted on target embeddings, was more accurate than its teacher, and confirmation bias [@arazo] was limited by keeping only the most confident tails."),
]
for a, b in ADD:
    assert a in body, a[:70]
    body = body.replace(a, b, 1)

order = []
for g in re.findall(r"\[(@[^\]]+)\]", body):
    for k in g.split(","):
        k = k.strip()[1:]
        if k not in order:
            order.append(k)
assert set(order) <= set(REF), set(order) - set(REF)
num = {k: i + 1 for i, k in enumerate(order)}


def to_num(match):
    n = sorted(num[k.strip()[1:]] for k in match.group(1).split(","))
    parts, i = [], 0
    while i < len(n):
        j = i
        while j + 1 < len(n) and n[j + 1] == n[j] + 1:
            j += 1
        parts.append(f"{n[i]}–{n[j]}" if j - i >= 2 else ",".join(map(str, n[i:j + 1])))
        i = j + 1
    return "[" + ",".join(parts) + "]"


body = re.sub(r"\[(@[^\]]+)\]", to_num, body)
reflist = "\n".join(f"{i + 1}. {REF[k]}" for i, k in enumerate(order))
P.write_text(body + "# References\n\n" + reflist + "\n", encoding="utf-8")
yrs = [int(re.search(r"\*\*(\d{4})\*\*|(\d{4})[;,. ]", REF[k]).group(1) or re.search(r"(\d{4})", REF[k]).group(1)) for k in order]
print("references:", len(order), "| before 2020:", [k for k in order if k in
      ("sun", "ganin", "blum", "lee", "youden", "holm", "veeling", "bejnordi", "litjens", "schmidt", "paszke", "pedregosa")])
print("unused:", sorted(set(REF) - set(order)))
