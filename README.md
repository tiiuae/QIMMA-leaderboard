<h1 align="center"><strong>QIMMA LEADERBOARD</strong></h1>
<h3 align="center">A platform for evaluating and comparing the performance of Arabic Large Language Models (LLMs)</h3>

<p align="center">
  <a href="https://github.com/tiiuae/QIMMA-leaderboard.git">GitHub</a>
</p>

---

## ⛰️ QIMMA Leaderboard
**QIMMA** is a quality-assured Arabic LLM leaderboard that implements systematic benchmark validation at its core. Benchmarks were aggregated based on a multi-model assessment pipeline, which combines automated LLM judgment with human review to surface and resolve systematic quality issues in well-established Arabic benchmarks before evaluation. 

### 💡Leaderboard Main Feature:
- A well curated, multi-domain, multi-task evaluation suite of over 52k samples.
- Tasks that are grounded predominantly in native Arabic content (with the exception of code evaluation tasks).
- Code evaluation tasks, which are language-agnostic by nature, with preserved linguistic authenticity and cultural nuance without the compromise of loss in translated benchmarks. 
- Transparent implementation via LightEval and public release of per-sample inference outputs make QIMMA a reproducible and community-extensible foundation for Arabic NLP evaluation.
---

## 🚀 Key Results

---

<!-- ## 📦 How to Use the Benchmark -->
## 📦 Evaluate Your Model

1. Clone QIMMA-leaderboard repo
```bash
git clone https://github.com/tiiuae/QIMMA-leaderboard.git
```
2. Setup your conda environment and install required modules
```bash
conda create -n qimma_eval python==3.11
conda activate qimma_eval
bash install_req.sh
huggingface-cli login --token <HF-token> ## ignore if evaluated model is stored locally  
```

3. Launch evaluation scripts

```bash
bash run_all_evals.sh
```
Modify the configs in the above path to specify the model and other evaluation parameters (e.g., chat_template, engine, etc.).

All evaluation is built on:
- `lighteval` for non-code tasks
- `evalplus` for code pass@1 metrics
- `fannorflop` ?

📁 The datasets are available on HuggingFace:
?

---

## 🪪 Licence

[Falcon LLM Licence](https://falconllm.tii.ae/falcon-terms-and-conditions.html)


## 📝 Citation

If you use QIMMA in your research, please cite our [paper]():

```bibtex
```