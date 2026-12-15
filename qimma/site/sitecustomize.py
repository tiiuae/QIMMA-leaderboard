"""Python start-up hook for QIMMA evaluations (put this directory on PYTHONPATH).

Patches are applied lazily, when the target module is imported, so they reach
vLLM worker processes too. They only change what fails otherwise:

* chat templates that require a thinking field on assistant turns (Jais-3)
  are retried with an empty one when, and only when, they raise that error;
* DeepSeek-V4 (no Jinja chat template, only a Python encoder) gets a template
  that matches its encoder byte for byte;
* configs and tokenizers of custom-code models are retried with
  trust_remote_code, which every suite already uses for the model itself;
* vLLM runs text-only (QIMMA has no image inputs) and takes optional engine
  arguments from QIMMA_ENGINE_ARGS / QIMMA_ENGINE_OVERRIDES;
* multi-node runs (QIMMA_PP_SIZE > 1) put every vLLM engine on the Ray cluster,
  pipeline-parallel across nodes;
* lm-eval frees the evaluated model before its LLM judge is loaded;
* compatibility shims for transformers / sentencepiece / brotli versions.
"""
import functools
import importlib.abc
import importlib.util
import inspect
import sys

_THINK_KEYS = ("think", "think_fast", "think_faster", "reasoning", "reasoning_content")
_MARKER = "missing a thinking field"


def _add_empty_thinking(messages):
    fixed = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and not any(k in m for k in _THINK_KEYS):
            m = dict(m, reasoning_content="")
        fixed.append(m)
    return fixed


def _patch_tokenizer(module):
    base = getattr(module, "PreTrainedTokenizerBase", None)
    if base is None or getattr(base.apply_chat_template, "_qimma_patched", False):
        return
    original = base.apply_chat_template

    @functools.wraps(original)
    def apply_chat_template(self, conversation, *args, **kwargs):
        try:
            return original(self, conversation, *args, **kwargs)
        except Exception as exc:  # jinja2 TemplateError from raise_exception()
            if _MARKER not in str(exc):
                raise
            if conversation and isinstance(conversation[0], (list, tuple)):
                conversation = [_add_empty_thinking(c) for c in conversation]
            else:
                conversation = _add_empty_thinking(conversation)
            return original(self, conversation, *args, **kwargs)

    apply_chat_template._qimma_patched = True
    base.apply_chat_template = apply_chat_template


def _patch_httpx2_brotli(module):
    # httpx2 calls brotli's Decompressor.process(data, output_buffer_limit=...),
    # which brotli < 1.2 rejects ("process() takes no keyword arguments").
    # Model downloads failed whenever the server sent a brotli response.
    dec = getattr(module, "BrotliDecoder", None)
    if dec is None or getattr(dec.__init__, "_qimma_patched", False):
        return
    original_init = dec.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        raw = self._decompress
        try:
            raw(b"", output_buffer_limit=1)
        except TypeError:
            self._decompress = lambda data, output_buffer_limit=None: raw(data)

    __init__._qimma_patched = True
    dec.__init__ = __init__


def _patch_engine_args(module):
    for cls_name in ("EngineArgs", "AsyncEngineArgs"):
        cls = getattr(module, cls_name, None)
        if cls is None or getattr(cls.__init__, "_qimma_patched", False):
            continue
        original_init = cls.__init__

        @functools.wraps(original_init)
        def __init__(self, *args, _orig=original_init, **kwargs):
            _apply_multinode(kwargs)
            _apply_text_only(kwargs)
            _orig(self, *args, **kwargs)

        __init__._qimma_patched = True
        cls.__init__ = __init__


def _apply_multinode(kwargs):
    # Multi-node runs (QIMMA_PP_SIZE > 1, set by run_evals.sh on the head node):
    # every suite's offline vLLM engine runs on the Ray cluster spanning the
    # nodes, tensor-parallel inside a node and pipeline-parallel across nodes.
    # The suites need no changes and their prompts stay the same.
    import os
    pp = int(os.environ.get("QIMMA_PP_SIZE", "1") or 1)
    if pp > 1:
        kwargs.setdefault("pipeline_parallel_size", pp)
        kwargs.setdefault("distributed_executor_backend", "ray")


def _apply_text_only(kwargs):
    # Qimma's tasks are text-only. EvalPlus and FannOrFlop already
    # start vLLM with language_model_only=True; lm-eval does not, so for
    # vision-language models (MiniMax-M3) vLLM profiled a dummy video input
    # through the model's own processor, which failed ("_preprocess() missing
    # 1 required positional argument: 'do_convert_rgb'"). Default it to True;
    # an explicit value wins. QIMMA_TEXT_ONLY=0 turns the default off.
    import json, os
    if os.environ.get("QIMMA_TEXT_ONLY", "1") != "0":
        kwargs.setdefault("language_model_only", True)
    # Per-job engine defaults as comma-separated key=value pairs (values parsed
    # as JSON when possible: false, 64, ...), e.g. for MiniMax-M3, whose mixed
    # attention types have no common KV block size with prefix caching:
    #   QIMMA_ENGINE_ARGS=enable_prefix_caching=false
    # Values a suite passes explicitly still win.
    # QIMMA_ENGINE_OVERRIDES (same format) replaces even values a suite passes
    # explicitly, e.g. enforce_eager, which lm-eval always passes (False).
    for env_name, force in (("QIMMA_ENGINE_ARGS", False), ("QIMMA_ENGINE_OVERRIDES", True)):
        for pair in filter(None, (os.environ.get(env_name) or "").split(",")):
            key, _, raw = pair.partition("=")
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw
            if force:
                kwargs[key.strip()] = value
            else:
                kwargs.setdefault(key.strip(), value)


def _retry_with_trust_remote_code(module, cls_name):
    # Some suites load a config or tokenizer without trust_remote_code although
    # they pass it everywhere else: FannOrFlop's generate.py (AutoConfig) and
    # EvalPlus's vLLM provider (AutoTokenizer), so custom-code models (Jais-3,
    # Kimi-K2.6) fail. Retry with trust_remote_code=True only on that error;
    # all suites already run these models with trust_remote_code.
    cls = getattr(module, cls_name, None)
    if cls is None or getattr(cls.from_pretrained, "_qimma_patched", False):
        return
    original = cls.from_pretrained.__func__

    def from_pretrained(klass, *args, **kwargs):
        try:
            return original(klass, *args, **kwargs)
        except ValueError as exc:
            if "contains custom code" not in str(exc) or kwargs.get("trust_remote_code"):
                raise
            kwargs["trust_remote_code"] = True
            return original(klass, *args, **kwargs)

    from_pretrained._qimma_patched = True
    cls.from_pretrained = classmethod(from_pretrained)


# Model types vLLM ships a config class for but transformers does not know
# (transformers 5.20.2 has deepseek_v4 but not deepseek_v41). The job script,
# FannOrFlop and lm-eval load configs through AutoConfig and failed on them.
_VLLM_ONLY_CONFIGS = {"deepseek_v41": "DeepseekV41Config"}


def _register_vllm_configs(module):
    # Only when AutoConfig rejects one of these types: importing vLLM here,
    # during the transformers import, would be circular.
    cls = getattr(module, "AutoConfig", None)
    if cls is None or getattr(cls.from_pretrained, "_qimma_vllm_configs", False):
        return
    original = cls.from_pretrained.__func__

    def from_pretrained(klass, *args, **kwargs):
        try:
            return original(klass, *args, **kwargs)
        except ValueError as exc:
            hit = next((t for t in _VLLM_ONLY_CONFIGS if f"`{t}`" in str(exc)), None)
            if hit is None:
                raise
            import vllm.transformers_utils.configs as vllm_configs
            klass.register(hit, getattr(vllm_configs, _VLLM_ONLY_CONFIGS[hit]), exist_ok=True)
            return original(klass, *args, **kwargs)

    from_pretrained._qimma_vllm_configs = True
    cls.from_pretrained = classmethod(from_pretrained)


def _patch_auto_config(module):
    _retry_with_trust_remote_code(module, "AutoConfig")
    _register_vllm_configs(module)


# DeepSeek-V4 ships no Jinja chat template, only a Python encoder
# (encoding/encoding_dsv4.py). Without one, EvalPlus fell back to base-model
# prompts and lm-eval's apply_chat_template raised. This template matches
# encode_messages() for system/user/assistant turns (checked byte for byte,
# thinking and chat mode); with no enable_thinking it opens <think>, the
# official default, without vLLM's "Reasoning Effort" system prompt.
_DSV4_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'system' -%}{{ m['content'] }}"
    "{%- elif m['role'] == 'user' -%}<｜User｜>{{ m['content'] }}"
    "{%- elif m['role'] == 'assistant' -%}<｜Assistant｜>"
    "{%- if m.get('reasoning_content') -%}<think>{{ m['reasoning_content'] }}</think>{%- else -%}</think>{%- endif -%}"
    "{{ m['content'] }}<｜end▁of▁sentence｜>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<｜Assistant｜>"
    "{%- if enable_thinking is defined and not enable_thinking -%}</think>{%- else -%}<think>{%- endif -%}"
    "{%- endif -%}"
)


def _set_missing_chat_template(tok):
    if tok is None or getattr(tok, "chat_template", None):
        return
    try:
        from huggingface_hub import try_to_load_from_cache
        found = try_to_load_from_cache(str(getattr(tok, "name_or_path", "")), "encoding/encoding_dsv4.py")
    except Exception:
        return
    if isinstance(found, str):
        tok.chat_template = _DSV4_CHAT_TEMPLATE


def _patch_auto_tokenizer(module):
    _retry_with_trust_remote_code(module, "AutoTokenizer")
    cls = getattr(module, "AutoTokenizer", None)
    if cls is None or getattr(cls.from_pretrained, "_qimma_template_patched", False):
        return
    loader = cls.from_pretrained.__func__

    def from_pretrained(klass, *args, **kwargs):
        tok = loader(klass, *args, **kwargs)
        _set_missing_chat_template(tok)
        return tok

    from_pretrained._qimma_patched = True
    from_pretrained._qimma_template_patched = True
    cls.from_pretrained = classmethod(from_pretrained)


def _patch_pixtral(module):
    # vLLM 0.30's Pixtral code (Mistral-Small-4's vision encoder) imports two
    # names that transformers >= 5.18 removed: PixtralRotaryEmbedding (renamed
    # PixtralVisionRotaryEmbedding; its device argument was already deprecated
    # in 5.16) and position_ids_in_meshgrid. Provide both. They only run on
    # image inputs; Qimma's evals are text-only.
    if not hasattr(module, "PixtralRotaryEmbedding") and hasattr(module, "PixtralVisionRotaryEmbedding"):
        class PixtralRotaryEmbedding(module.PixtralVisionRotaryEmbedding):
            def __init__(self, config, device=None):
                super().__init__(config)

        module.PixtralRotaryEmbedding = PixtralRotaryEmbedding
    if not hasattr(module, "position_ids_in_meshgrid"):
        import torch

        def position_ids_in_meshgrid(patch_embeds_list, max_width):  # from transformers 5.16.1
            positions = []
            for patch in patch_embeds_list:
                height, width = patch.shape[-2:]
                mesh = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
                h_grid, v_grid = torch.stack(mesh, dim=-1).reshape(-1, 2).chunk(2, -1)
                ids = h_grid * max_width + v_grid
                positions.append(ids[:, 0])
            return torch.cat(positions)

        module.position_ids_in_meshgrid = position_ids_in_meshgrid


def _patch_lmeval_vllm(module):
    # lm-eval generates for every task first, then scores; the QIMMA LLM judge
    # (Qwen3.5-27B for ArabLegalQA and MedArabiQ) loads during scoring. With
    # DP > 1 vLLM's Ray workers have already exited by then, but with DP = 1 the
    # engine lives in this process and still holds ~90% of each GPU, so the
    # judge could run out of memory. All QIMMA tasks are generate_until, so the
    # model is not needed after that call: free it before scoring starts.
    import os
    cls = getattr(module, "VLLM", None)
    if cls is None or getattr(cls.generate_until, "_qimma_patched", False):
        return
    original = cls.generate_until

    class _OriginalArgsCacheHook:
        # lm-eval's vLLM backend saves each answer under its *modified*
        # generation kwargs (do_sample dropped, EOS added to until, max_gen_toks
        # set), while --use_cache looks answers up under the request's original
        # args, so a rerun never found them. Save under the original args.
        def __init__(self, hook, requests):
            self.hook = hook
            self.args_by_context = {req.args[0]: req.args for req in requests}

        def add_partial(self, attr, req, res):
            original_args = self.args_by_context.get(req[0]) if attr == "generate_until" else None
            self.hook.add_partial(attr, original_args or req, res)

    @functools.wraps(original)
    def generate_until(self, *args, **kwargs):
        requests = args[0] if args else kwargs.get("requests", [])
        hook = self.cache_hook
        if getattr(hook, "dbdict", None) is not None:  # --use_cache is on
            self.cache_hook = _OriginalArgsCacheHook(hook, requests)
        try:
            out = original(self, *args, **kwargs)
        finally:
            self.cache_hook = hook
        _restore_hf_configs()
        if os.environ.get("QIMMA_FREE_ENGINE_BEFORE_SCORING", "1") == "1" \
                and getattr(self, "data_parallel_size", 1) <= 1 and getattr(self, "model", None) is not None:
            _free_vllm_engine(self)
        return out

    generate_until._qimma_patched = True
    cls.generate_until = generate_until


def _restore_hf_configs():
    # When vLLM loads a model whose type is in its own config registry (qwen3_5,
    # qwen3_5_moe, ...), it registers its config class in transformers'
    # AutoConfig for the whole process. The LLM judge (Qwen3.5-27B, type
    # qwen3_5) then loaded with vLLM's class and failed with "'Qwen3_5Config'
    # object has no attribute 'vocab_size'" (Cloudflare/clef, Qwen3.8-27B).
    # Generation is over: drop the registrations that shadow a transformers
    # built-in class, so the judge loads with the transformers one.
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING, CONFIG_MAPPING_NAMES
        extra = getattr(CONFIG_MAPPING, "_extra_content", None)
        if not isinstance(extra, dict):
            return
        shadowed = [key for key in extra if key in CONFIG_MAPPING_NAMES]
        for key in shadowed:
            del extra[key]
        if shadowed:
            print(f"[qimma] judge: transformers config classes restored for {shadowed}", flush=True)
    except Exception as exc:
        print(f"[qimma] config restore warning: {exc}", flush=True)


def _free_vllm_engine(lm):
    import gc
    try:
        if not getattr(lm, "_max_length", None):  # max_length reads the engine; keep it
            lm._max_length = lm.model.llm_engine.model_config.max_model_len
    except Exception:
        pass
    try:
        engine_core = getattr(lm.model.llm_engine, "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()
    except Exception as exc:
        print(f"[qimma] vLLM engine shutdown warning: {exc}", flush=True)
    lm.model = None
    gc.collect()
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())]
            print(f"[qimma] freed the evaluated model before scoring; free GPU GiB: {[round(f, 1) for f in free]}", flush=True)
    except Exception:
        pass



# sentencepiece 0.2.3's generated sentencepiece_model_pb2 needs protobuf >= 7.36,
# but the image (vLLM 0.30) runs protobuf 5.29, so importing it raises
# VersionError. transformers then falls back to reading tokenizer.model as a
# tiktoken file and fails ("Error parsing line b'\x0e'"), which breaks every
# model that ships only a SentencePiece tokenizer.model (e.g. ALLaM-7B). Use
# transformers' bundled schema (sentencepiece_model_pb2_new) instead.
def _patch_protobuf(module):
    original = module.import_protobuf

    def import_protobuf(error_message=""):
        try:
            return original(error_message)
        except Exception as exc:
            if type(exc).__name__ != "VersionError":
                raise
            from transformers.utils import sentencepiece_model_pb2_new
            return sentencepiece_model_pb2_new

    module.import_protobuf = import_protobuf


_TARGETS = {
    "transformers.convert_slow_tokenizer": _patch_protobuf,
    "lm_eval.models.vllm_causallms": _patch_lmeval_vllm,
    "transformers.models.pixtral.modeling_pixtral": _patch_pixtral,
    "transformers.models.auto.configuration_auto": _patch_auto_config,
    "transformers.models.auto.tokenization_auto": _patch_auto_tokenizer,
    "transformers.tokenization_utils_base": _patch_tokenizer,
    "httpx2._decoders": _patch_httpx2_brotli,
    "vllm.engine.arg_utils": _patch_engine_args,
}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        patch = _TARGETS.get(fullname)
        if patch is None:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


for _name, _patch in _TARGETS.items():
    if _name in sys.modules:
        _patch(sys.modules[_name])
sys.meta_path.insert(0, _Finder())
