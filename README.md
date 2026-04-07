<h1 align="center"><strong>QIMMA ⛰ قِمّة</strong></h1>
<h3 align="center">A quality-first Arabic LLM leaderboard that validates benchmarks before evaluating models.</h3>

<p align="center">
  <a href="https://huggingface.co/blog/tiiuae/qimma-arabic-leaderboard">📖 Blog Post</a>
  &nbsp;•&nbsp;
  <a href="https://huggingface.co/spaces/qimma/leaderboard">🏆 Leaderboard</a>
  &nbsp;•&nbsp;
  <a href="https://arxiv.org/pdf/2604.03395">📄 Paper</a>
</p>



## ⛰️ QIMMA Leaderboard
**QIMMA** is a quality-assured Arabic LLM leaderboard that implements systematic benchmark validation at its core. Benchmarks were aggregated based on a multi-model assessment pipeline, which combines automated LLM judgment with human review to surface and resolve systematic quality issues in well-established Arabic benchmarks before evaluation. 

<div align="center">
<table style="width:75%; border-collapse:collapse; font-size:1.05em;">
  <tbody>
    <tr style="background-color:#EDE7F6;">
      <td style="padding:10px 16px; font-weight:bold;">📚 Benchmarks</td>
      <td style="padding:10px 16px;">14 source benchmarks, 109 subsets</td>
    </tr>
    <tr style="background-color:#F9F6FF;">
      <td style="padding:10px 16px; font-weight:bold;">🗂️ Domains</td>
      <td style="padding:10px 16px;">7 (Cultural, STEM, Legal, Medical, Safety, Poetry & Literature, Coding)</td>
    </tr>
    <tr style="background-color:#EDE7F6;">
      <td style="padding:10px 16px; font-weight:bold;">📝 Task Types</td>
      <td style="padding:10px 16px;">MCQ, Generative QA, Code Generation</td>
    </tr>
    <tr style="background-color:#F9F6FF;">
      <td style="padding:10px 16px; font-weight:bold;">🔢 Samples</td>
      <td style="padding:10px 16px;">52,000+ quality-validated samples</td>
    </tr>
    <tr style="background-color:#EDE7F6;">
      <td style="padding:10px 16px; font-weight:bold;">🌍 Native Arabic Content</td>
      <td style="padding:10px 16px;">~99% (exception: code evaluation)</td>
    </tr>
    <tr style="background-color:#F9F6FF;">
      <td style="padding:10px 16px; font-weight:bold;">⚙️ Evaluation Frameworks</td>
      <td style="padding:10px 16px;">LightEval, EvalPlus, FannOrFlop</td>
    </tr>
    <tr style="background-color:#EDE7F6;">
      <td style="padding:10px 16px; font-weight:bold;">🤖 Models Evaluated</td>
      <td style="padding:10px 16px;">46+ open-source models (live, continuously updated)</td>
    </tr>
  </tbody>
</table>
</div>

<i>QIMMA is the only platform combining all five properties: open source, predominantly native Arabic content, systematic quality validation, code evaluation, and public per-sample inference outputs.</i>



## 🚀 Key Observations

The pipeline revealed recurring quality issues across benchmarks; not isolated errors, but **systematic patterns** reflecting gaps in how benchmarks were originally constructed. Interestingly, dataset size does not predict quality. Large benchmarks can have significant issues; smaller ones can be clean. Scale alone is not a quality guarantee. Code benchmarks, on the other hand, required a different intervention. Rather than discarding samples, we **refined the Arabic problem statements** in 3LM's Arabic adaptations of HumanEval+ and MBPP+ leaving task identifiers, reference solutions, and test suites completely unchanged; the modification rates were striking. 

To view the details and the numbers, checkout our <a href="https://huggingface.co/blog/tiiuae/qimma-arabic-leaderboard">blogpost</a>.


## 📊 Evaluation Setup

### Evaluation Framework

QIMMA uses [LightEval](https://github.com/huggingface/lighteval), [EvalPlus](https://github.com/evalplus/evalplus) and [FannOrFlop](https://github.com/mbzuai-oryx/FannOrFlop) as its evaluation framework, chosen for consistency, multilingual community adoption, and reproducibility.

### Metrics by Task Type

| Task Type | Metric | Benchmarks |
|---|---|---|
| MCQ | Normalized Log-Likelihood accuracy | AraDiCE-Culture, ArabicMMLU, ArabCulture, PalmX, 3LM STEM, MedArabiQ, GAT, MedAraBench, AraTrust |
| Multi-select MCQ | Probability mass on gold choices | MizanQA |
| Generative QA | F1 BERTScore (AraBERT v02) | MedArabiQ, ArabLegalQA, FannOrFlop |
| Code | Pass@1 | 3LM HumanEval+, 3LM MBPP+ |

### Prompt Templates

QIMMA standardizes prompting by question format, with six template types:

- **MCQ**: generic multiple choice
- **MCQ-C**: multiple choice with context passage
- **MCQ-I**: multiple choice with specific instructions (GAT analogy/completion)
- **QA**: generic open-ended QA
- **QA-C**: QA with context
- **QA-F**: fill-in-the-blank QA

![image](https://cdn-uploads.huggingface.co/production/uploads/659bc8a7b0f43ed69f0b2300/C-WxGverw4w_pnf6IRUsB.png)

All prompts are in Arabic. For MizanQA, ArabCulture and FannOrFlop benchmark-specific system prompts from the original papers are preserved.

<!-- ## 📦 How to Use the Benchmark -->
## 📦 Evaluate Your Model

1. Clone QIMMA-leaderboard repo
```bash
##NOTE: ensure git lfs is installed to get extract files during cloning: 
apt-get update && apt-get install -y git-lfs
git lfs install
##then clone
git clone --recurse-submodules https://github.com/tiiuae/QIMMA-leaderboard.git
```
2. Setup your conda environment and install required modules
```bash
conda create -n qimma_eval python==3.11 -y
conda activate qimma_eval
cd QIMMA-leaderboard/
bash install_req.sh
huggingface-cli login --token <HF-token> ## ignore if evaluated model is stored locally  
```

3. Modify the configs to specify any specific evaluation parameters (e.g., tp, output file, etc.) for each evaluation framework:

```bash
📁 QIMMA-leaderboard
  📁 configs
    📄 evalplus.yaml
    📄 FannOrFlop.yaml
    📄 lighteval.yaml
```

4. Launch evaluation scripts

```bash
bash run_evals.sh --model <model_name> --type <model_type: base or instruct> --framework <Valid options: all, LightEval, EvalPlus, FannOrFlop> --tp <tensor parallelism> --dtype <torch_type default auto>
#example: bash run_evals.sh --model Qwen/Qwen3-4B-Base --type base --framework all --tp 8 
```



## 🪪 Licence

[Falcon LLM Licence](https://falconllm.tii.ae/falcon-terms-and-conditions.html)


## 📚 Citation

```bibtex
@misc{alqadi2026arabicbenchmarksreliableqimmas,
      title={Are Arabic Benchmarks Reliable? QIMMA's Quality-First Approach to LLM Evaluation}, 
      author={Leen AlQadi and Ahmed Alzubaidi and Mohammed Alyafeai and Hamza Alobeidli and Maitha Alhammadi and Shaikha Alsuwaidi and Omar Alkaabi and Basma El Amel Boussaha and Hakim Hacid},
      year={2026},
      eprint={2604.03395},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2604.03395}, 
}
```
