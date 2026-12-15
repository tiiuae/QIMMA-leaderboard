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
      <td style="padding:10px 16px;">14</td>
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
      <td style="padding:10px 16px; font-weight:bold;">🌍 Native Arabic Content</td>
      <td style="padding:10px 16px;">~99% (exception: code evaluation)</td>
    </tr>
    <tr style="background-color:#EDE7F6;">
      <td style="padding:10px 16px; font-weight:bold;">⚙️ Evaluation Frameworks</td>
      <td style="padding:10px 16px;">LM Evaluation Harness, EvalPlus, FannOrFlop</td>
    </tr>
    <tr style="background-color:#F9F6FF;">
      <td style="padding:10px 16px; font-weight:bold;">🤖 Models</td>
      <td style="padding:10px 16px;">Instruct models, open weights (live, continuously updated)</td>
    </tr>
  </tbody>
</table>
</div>

<i>QIMMA is the only platform combining all five properties: open source, predominantly native Arabic content, systematic quality validation, code evaluation, and public per-sample inference outputs.</i>



## 🆕 What changed in v2

- **LM Evaluation Harness instead of LightEval.** Multiple-choice and generative QA tasks run on the [QIMMA fork of the LM Evaluation Harness](https://github.com/tiiuae/qimma-lm-evaluation-harness) with vLLM.
- **Accuracy instead of log-probabilities.** Models write their answer. Multiple-choice tasks use exact match on the extracted answer instead of comparing option log-probabilities.
- **An LLM judge scores open answers.** ArabLegalQA, FannOrFlop and the free-form part of MedArabiQ are graded by a judge model, Qwen3.5-27B (BERTScore in v1).
- **Instruct models only.** Every model answers through its chat template, with its default reasoning setting. Base models are not evaluated.
- **Large models.** Models with hundreds of billions of parameters (DeepSeek, GLM, Kimi, Qwen, ...) run across several GPU nodes.
- **Alyah joins, 3LM STEM leaves.** Alyah, a native Arabic cultural benchmark, is new in v2. 3LM STEM is no longer part of the leaderboard.



## 🚀 Key Observations

The pipeline revealed recurring quality issues across benchmarks; not isolated errors, but **systematic patterns** reflecting gaps in how benchmarks were originally constructed. Interestingly, dataset size does not predict quality. Large benchmarks can have significant issues; smaller ones can be clean. Scale alone is not a quality guarantee. Code benchmarks, on the other hand, required a different intervention. Rather than discarding samples, we **refined the Arabic problem statements** in 3LM's Arabic adaptations of HumanEval+ and MBPP+ leaving task identifiers, reference solutions, and test suites completely unchanged; the modification rates were striking.

To view the details and the numbers, checkout our <a href="https://huggingface.co/blog/tiiuae/qimma-arabic-leaderboard">blogpost</a>.


## 📊 Evaluation Setup

### Evaluation Frameworks

| Framework | Benchmarks |
|---|---|
| [LM Evaluation Harness](https://github.com/tiiuae/qimma-lm-evaluation-harness) (QIMMA fork) | AraDiCE-Culture, ArabicMMLU, ArabCulture, PalmX, Alyah, AraTrust, GAT, MedAraBench, MedArabiQ, MizanQA, ArabLegalQA |
| [EvalPlus](https://github.com/evalplus/evalplus) (QIMMA fork) | 3LM HumanEval+, 3LM MBPP+ |
| [FannOrFlop](https://github.com/mbzuai-oryx/FannOrFlop) | FannOrFlop |

All three run the model with vLLM, greedy decoding.

### Metrics by Task Type

| Task Type | Metric | Benchmarks |
|---|---|---|
| MCQ | Exact match on the extracted answer | AraDiCE-Culture, ArabicMMLU, ArabCulture, PalmX, Alyah, GAT, MedAraBench, AraTrust, MizanQA |
| Mixed | Exact match and LLM judge, four parts at 25% each | MedArabiQ |
| Generative QA | LLM judge (Qwen3.5-27B) | ArabLegalQA, FannOrFlop |
| Code | Pass@1 | 3LM HumanEval+, 3LM MBPP+ |

Multiple-choice answers must use the requested format, for example `<<ب>>`. An answer in any other form counts as wrong.

### Reasoning models

Models keep their default reasoning setting. Only the text after the end-of-thinking delimiter is scored. The delimiter is read from the model's chat template ([qimma/detect_thinking.py](qimma/detect_thinking.py)), for example `</think>`. FannOrFlop generates with a 32k context so that reasoning models have room to answer.

All prompts are in Arabic. For MizanQA, ArabCulture and FannOrFlop benchmark-specific system prompts from the original papers are preserved.

## 📦 Evaluate Your Model

1. Clone the repo with its submodules
```bash
## NOTE: git lfs is needed for the data files
apt-get update && apt-get install -y git-lfs
git lfs install
git clone --recurse-submodules https://github.com/tiiuae/QIMMA-leaderboard.git
```
2. Set up a Python environment and install the frameworks
```bash
conda create -n qimma_eval python==3.12 -y
conda activate qimma_eval
cd QIMMA-leaderboard/
bash install_req.sh
hf auth login   # skip if the model is stored locally
```

3. Run the evaluation on a GPU node

```bash
bash run_evals.sh --model <instruct model> [--framework all|lmeval|evalplus|fannorflop] [--output-dir results]
# example: bash run_evals.sh --model Qwen/Qwen3-8B
```

Optional flags: `--tp` (tensor parallelism for EvalPlus and FannOrFlop, detected from the model config by default), `--dtype` (default `auto`), `--think-end-token` (override the detected end-of-thinking delimiter).

The LLM judge (Qwen3.5-27B) is loaded on the same node after generation. Results and logs are written to `--output-dir`:

```bash
📁 results
  📁 lmeval       # LM Evaluation Harness results and per-sample outputs
  📁 evalplus     # EvalPlus samples and pass@1
  📁 fannorflop   # FannOrFlop judge scores
  📁 logs
```

### Repository layout

```bash
📁 QIMMA-leaderboard
  📄 run_evals.sh               # runs the three frameworks
  📄 install_req.sh             # installs them
  📁 qimma
    📄 run_qimma_lmeval.py      # LM Evaluation Harness launcher (tasks, vLLM settings, TP/DP)
    📄 detect_thinking.py       # end-of-thinking delimiter from the chat template
    📄 resolve_model.py         # TP, context length and dtype for EvalPlus and FannOrFlop
    📄 group_scores.py          # MedArabiQ group score (mixed metrics)
    📁 site/sitecustomize.py    # runtime fixes for vLLM and lm-eval
  📁 frameworks                 # git submodules
    📁 qimma-lm-evaluation-harness
    📁 evalplus_qimma
    📁 FannOrFlop
```

## 🪪 Licence

[Falcon LLM Licence](https://falconllm.tii.ae/falcon-terms-and-conditions.html)


## 📚 Citation

```bibtex
@misc{alqadi2026arabicbenchmarksreliableqimmas,
      title={Are Arabic Benchmarks Reliable? QIMMA's Quality-First Approach to LLM Evaluation},
      author={Leen AlQadi and Ahmed Alzubaidi and Mohammed Alyafeai and Maitha Alhammadi and Shaikha Alsuwaidi and Omar Alkaabi and Basma El Amel Boussaha and Hakim Hacid},
      year={2026},
      eprint={2604.03395},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2604.03395},
}
```
