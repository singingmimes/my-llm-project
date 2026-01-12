import requests
import json
from datetime import datetime
import time
import argparse
import os

# Configuration
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
NUM_RUNS = 3

def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Run LLM benchmark tests with specified model and prompts"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Name of the Ollama model to use (e.g., mistral, llama2)"
    )
    parser.add_argument(
        "--prompts",
        required=True,
        help="Path to prompts file (e.g., prompts.txt)"
    )
    return parser.parse_args()

def generate_output_filename(model, prompts_file):
    """Generate output filename based on model and prompts file"""
    # Remove .txt extension if present
    prompts_name = os.path.splitext(os.path.basename(prompts_file))[0]
    filename = f"benchmark_results_{model}_{prompts_name}.json"
    return filename

def read_prompts(filename):
    """Read prompts from text file (one per line)"""
    with open(filename, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts

def query_ollama(prompt, model):
    """Send a prompt to Ollama and get response"""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "")
    except requests.exceptions.RequestException as e:
        print(f"Error querying Ollama: {e}")
        return None

def run_benchmark(model, prompts_file, output_file):
    """Run prompts NUM_RUNS times and save results"""
    prompts = read_prompts(prompts_file)
    
    if not prompts:
        print(f"No prompts found in {prompts_file}")
        return
    
    print(f"Model: {model}")
    print(f"Prompts file: {prompts_file}")
    print(f"Output file: {output_file}")
    print(f"Loaded {len(prompts)} prompts")
    print(f"Running {NUM_RUNS} iterations...")
    print(f"Total requests: {len(prompts) * NUM_RUNS}\n")
    
    results = []
    start_time = datetime.now()
    request_count = 0
    
    for run_num in range(1, NUM_RUNS + 1):
        print(f"Run {run_num}/{NUM_RUNS}", end="\r")
        
        for prompt_idx, prompt in enumerate(prompts):
            response = query_ollama(prompt, model)
            request_count += 1
            
            if response is not None:
                result_entry = {
                    "run": run_num,
                    "prompt_index": prompt_idx,
                    "prompt": prompt,
                    "response": response,
                    "timestamp": datetime.now().isoformat()
                }
                results.append(result_entry)
            else:
                print(f"\nFailed at run {run_num}, prompt {prompt_idx}")
                break
    
    # Save results to JSON
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    end_time = datetime.now()
    elapsed = end_time - start_time
    
    print(f"\n\nBenchmark complete!")
    print(f"Total requests: {request_count}")
    print(f"Total time: {elapsed}")
    print(f"Time per request: {elapsed.total_seconds() / request_count:.2f}s")
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    args = parse_arguments()
    output_file = generate_output_filename(args.model, args.prompts)
    run_benchmark(args.model, args.prompts, output_file)