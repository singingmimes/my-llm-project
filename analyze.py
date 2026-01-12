import json
from collections import defaultdict

def analyze_results(filename="benchmark_results.json"):
    """Analyze benchmark results for consistency and variations"""
    
    with open(filename, 'r') as f:
        results = json.load(f)
    
    # Group results by prompt
    by_prompt = defaultdict(list)
    for entry in results:
        prompt = entry['prompt']
        by_prompt[prompt].append(entry)
    
    print("=" * 80)
    print("LLM BENCHMARK ANALYSIS")
    print("=" * 80)
    print(f"\nTotal requests: {len(results)}")
    print(f"Number of unique prompts: {len(by_prompt)}")
    print(f"Number of runs per prompt: {len(by_prompt[list(by_prompt.keys())[0]])}")
    
    # Analyze each prompt
    for prompt_idx, (prompt, entries) in enumerate(by_prompt.items()):
        print(f"\n{'=' * 80}")
        print(f"PROMPT {prompt_idx + 1}:")
        print(f"{'=' * 80}")
        print(f"\nPrompt text: {prompt[:100]}...")
        print(f"\nResponses across {len(entries)} runs:")
        print("-" * 80)
        
        response_lengths = []
        for entry in entries:
            resp = entry['response']
            length = len(resp)
            response_lengths.append(length)
            print(f"\nRun {entry['run']}:")
            print(f"  Length: {length} characters")
            print(f"  First 150 chars: {resp[:150]}...")
        
        # Statistics
        avg_length = sum(response_lengths) / len(response_lengths)
        min_length = min(response_lengths)
        max_length = max(response_lengths)
        
        print(f"\n{'-' * 80}")
        print(f"Response length statistics:")
        print(f"  Average: {avg_length:.0f} characters")
        print(f"  Min: {min_length} characters")
        print(f"  Max: {max_length} characters")
        print(f"  Range: {max_length - min_length} characters")
        
        # Check for unique responses
        unique_responses = len(set(entry['response'] for entry in entries))
        print(f"\nUnique responses: {unique_responses} out of {len(entries)}")
        if unique_responses == len(entries):
            print("  ✓ All responses are different (high variability)")
        elif unique_responses == 1:
            print("  ✗ All responses are identical (no variability)")
        else:
            print(f"  ~ {unique_responses} unique variants found")

if __name__ == "__main__":
    analyze_results()