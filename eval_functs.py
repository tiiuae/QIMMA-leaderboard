from argparse import ArgumentParser
import subprocess
import os, sys
import yaml
import string

def lighteval_vllm(config):
    """
        Construct the lighteval command generic to all tasks/custom_tasks where vllm is deployed
    """
    model = config['model'].strip()
    TASKS  = config["tasks"].strip()
    OUTPUT_DIR  = config.get("OUTPUT_DIR", "lighteval_resutls").strip()
    model_args = f"model_name={model},tensor_parallel_size={config.get('tp', 1)},gpu_memory_utilization={config.get('gpu_memory_utilization', 0.85)},cache_dir={config.get('cache_dir', '.cache_vllm').strip()},language_model_only=True,enforce_eager=True,dtype=${config.get('dtype', 'auto')}"
    
    if config.get("model_type") == "base":
        model_args = model_args + f",override_chat_template=True"
    else:
        model_args = model_args + f",max_model_length=8192"
        
    max_samples = f"--max-samples {config.get('max_samples').strip()}" if config.get('max_samples') else ""
    save_details = f"--save-details " if config.get('save_details') else ""
    multilingual = f"--load-tasks-multilingual" if config.get('load-tasks-multilingual') else ""
    reason_tags = f"--remove-reasoning-tags" if config.get('remove_reasoning_tags') else ""

    command = (
        f"lighteval vllm "
        f"{model_args} "
        f"'{TASKS}' "
        f"--output-dir {OUTPUT_DIR} "
        f"{multilingual} "
        f"{max_samples} "
        f"{reason_tags} "
        f"{save_details} "
        
    )
    return command.strip()


def evalplus_qimma(config):

    model = config["model"]
    dataset = config["dataset"]
    backend = config.get("engine")

    tp = f"--tp {config.get('tp')} " if (config.get('tp') and backend == 'vllm') else ""
    greedy = "--greedy" if config.get("greedy") else ""
    
    force_base_prompt =  f"--force_base_prompt" if config.get("model_type")=="base" else ""
    output_file = f"--output-dir {config.get('output_dir')}"  if config.get('output_dir') else "--output-dir evalplus_results"
    command = (
        "evalplus.evaluate "
        f"--model {model} "
        f"--dataset {dataset} "         
        f"--backend {backend} "   
        f"{tp} "
        f"--dtype {config.get('dtype', 'auto')} "
        f"{greedy} "
        f"{force_base_prompt} " 
        f"{output_file}"

    )
    return command

def eval_local(backend, command):       
    if backend == "FannOrFlop":
        subprocess.run(f"{command}",
                        shell=True,
                        check=True,
                        cwd=os.path.join("frameworks", "FannOrFlop", "evaluation")
                    )
    else:
        subprocess.run(f"{command}", shell=True ,check=True)

def fannOrFlop(config):
    model = config["model"]
    evaluation_script = string.Template(config["evaluation_script"]).safe_substitute(os.environ)
    chat_template = "--apply_chat_template " if ((config.get("model_type") != "base") and (evaluation_script == 'generate') ) else ""
    dp = "--dp " if (config.get("dp", None) and (evaluation_script == 'generate') ) else ""
    tp = f"--tp {config.get('tp')} " if (config.get('tp', None) and (evaluation_script == 'generate') ) else ""
    output_dir = f"--out_dir {config.get('RESULTS_DIR', 'FannOrFlop_results')}" #if (evaluation_script == 'bertScore') else ""
    gen_path_name = f"{config.get('RESULTS_DIR', 'FannOrFlop_results')}"
    generation_dir = f"--gen_dir {gen_path_name} " if evaluation_script == 'bertscore' else ""

    command = (
        f"python {evaluation_script}.py "
        f"--model {model} "
        f"{chat_template}"
        f"{dp}"
        f"{tp}"
        f"--dtype {config.get('dtype', 'auto')} "
        f"{generation_dir}"
        f"{output_dir}"
    )

    return command

eval_mapper = {
    "lighteval": lighteval_vllm,
    "evalplus_qimma": evalplus_qimma,
    "FannOrFlop": fannOrFlop
}

def main(args):
    with open(args.config) as config_file:
        config = yaml.safe_load(config_file)
    
    # eval_func = eval_mapper.get(args.eval)
    backend = config["backend"]
    eval_func = eval_mapper.get(backend)
    
    if eval_func is None :
        command = eval_mapper(config)
        print("the passed eval is not defined")

    command = eval_func(config)    
    
    eval_local(backend, command)


if __name__ == '__main__':
    
    parser = ArgumentParser(description="Evaluation models on QIMMA Leaderboard")
    parser.add_argument('-c', '--config', help='path for yaml eval config')
    
    args = parser.parse_args()
    
    main(args)