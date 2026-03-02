from argparse import ArgumentParser
import subprocess
import os, sys
import yaml
import string


def lighteval(config):
    return _lighteval_vllm(config) if config.get("engine") == "vllm" else _lighteval_accelerate(config) 

def _lighteval_accelerate(config):
    """
        Construct the lighteval command generic to all tasks/custom_tasks
    """
    model = config["model"] 
    TASKS  = config["tasks"]
    OUTPUT_DIR  = config["OUTPUT_DIR"]
        
    model_args = f"model_name={model},dtype={config['precision']},trust_remote_code={config.get('trust_remote_code', False)},batch_size={config.get('batch_size', 1)}"
    accelerate_args = ""
    if  config['DP'] > 1:
        accelerate_args += f"--multi_gpu --num_processes={config['DP']} -m "
    else:
        accelerate_args += f"--num_processes=1 -m "
        
    model_parallel = ",model_parallel=False " if config['MP'] == 1 else ",model_parallel=True "
    max_samples = f"--max-samples {config.get('max_samples')}" if config.get('max_samples') else ""
    save_details = f"--save-details " if config.get('save_details') else ""
    template = f"--use-chat-template " if config.get('chat_template', False) else ""
    disable_thinking = f"--disable-thinking " if config.get('disable_thinking', False) else ""
    
    
    command = (
        f"accelerate launch {accelerate_args} lighteval accelerate "
        f"{model_args}{model_parallel} "
        f"'{TASKS}' "
        f"--output-dir {OUTPUT_DIR} "
        f"{template} "
        f"{disable_thinking} "
        f"{save_details} "
        f"{max_samples} "
    )
    
    return command

def _lighteval_vllm(config):
    """
        Construct the lighteval command generic to all tasks/custom_tasks where vllm is deployed
    """
    model = config['model']
    TASKS  = config["tasks"]
    OUTPUT_DIR  = config["OUTPUT_DIR"]
    model_args = f"model_name={model},tensor_parallel_size={config.get('tp', 1)},gpu_memory_utilization={config.get('gpu_memory_utilization', 0.85)},cache_dir={config.get('cache_dir', '.cache_vllm')}"
            
    max_samples = f"--max-samples {config.get('max_samples')}" if config.get('max_samples') else ""
    save_details = f"--save-details " if config.get('save_details') else ""
    # template = f"--use-chat-template " if config.get('chat_template', False) else ""
    disable_thinking = f"--disable-thinking " if config.get('disable_thinking', False) else ""
    multilingual = f"--load-tasks-multilingual" if config.get('load-tasks-multilingual') else ""

    command = (
        f"lighteval vllm "
        f"{model_args} "
        f"'{TASKS}' "
        f"--output-dir {OUTPUT_DIR} "
        # f"{template} "
        f"{disable_thinking} "
        f"{multilingual} "
        f"{save_details} "
        f"{max_samples} "
    )
    return command


def evalplus_qimma(config):

    model = config["model"]
    dataset = config["dataset"]
    backend = config.get("engine")

    tp = f"--tp {config.get('tp')} " if (config.get('tp') and backend == 'vllm') else ""
    # dtype = f"--dtype {config.get('dtype')}" if config.get('dtype') else ""


    greedy = "--greedy" if config.get("greedy") else ""
    force_base_prompt =  f"--force_base_prompt" if not config.get("chat_template") else ""
    enable_thinking = f"--enable_thinking {config.get('thinking_mode')}"  if config.get('thinking_mode') else ""
    # trailing_newline = f"--trailing_newline {config.get('trailing_newline')}"  if config.get('trailing_newline') else ""
    output_file = f"--output-file {config.get('output_file')}"  if config.get('output_file') else "--output-file results"
    command = (
        "evalplus.evaluate "
        f"--model {model} "
        f"--dataset {dataset} "         
        f"--backend {backend} "   
        f"{tp} "
        # f"{dtype} "
        f"{greedy} "
        f"{force_base_prompt} {enable_thinking}" 
        # f"{trailing_newline}"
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
    subprocess.run(f"{command}", shell=True ,check=True)

def fannOrFlop(config):
    model = config["model"]
    evaluation_script = string.Template(config["evaluation_script"]).safe_substitute(os.environ)
    chat_template = "--apply_chat_template" if (config.get("chat_template", None) and (evaluation_script == 'generate') ) else ""
    dp = " --dp" if (config.get("dp", None) and (evaluation_script == 'generate') ) else ""

    command = (
        f"python {evaluation_script}.py "
        f"--model {model} "
        f"{chat_template} "
        f"{dp} "
    )

    return command

eval_mapper = {
    "lighteval": lighteval,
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