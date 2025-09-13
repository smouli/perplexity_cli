#!/usr/bin/env python3
"""
Basic benchmarking script for lexical ranking methods (TF-IDF and BM25).
This doesn't require API keys and can test the ranking methods directly.
"""

import json
import time
from datetime import datetime
from pathlib import Path
import sys
import os

# Add current directory to Python path
sys.path.append(os.path.dirname(__file__))

def test_ranking_methods():
    """Test ranking methods directly without requiring API calls."""
    try:
        from perplex_cli import rerank_passages
    except ImportError as e:
        print(f"❌ Failed to import ranking functions: {e}")
        return None
    
    # Test queries and sample passages
    test_cases = [
        {
            "query": "machine learning neural networks",
            "passages": [
                "Machine learning is a subset of artificial intelligence that focuses on algorithms.",
                "Deep learning uses neural networks with multiple layers to learn representations.",
                "Natural language processing involves algorithms for understanding human language.",
                "Computer vision algorithms can recognize objects in images using machine learning.",
                "Reinforcement learning algorithms learn through interaction with an environment.",
                "Neural networks are computing systems inspired by biological neural networks.",
                "Supervised learning uses labeled training data to learn input-output mappings.",
                "Unsupervised learning finds hidden patterns in data without labeled examples."
            ]
        },
        {
            "query": "climate change environmental impact",
            "passages": [
                "Climate change refers to long-term shifts in global temperatures and weather patterns.",
                "Greenhouse gases like carbon dioxide trap heat in Earth's atmosphere.",
                "Environmental impact includes rising sea levels and extreme weather events.",
                "Renewable energy sources can help reduce carbon emissions and environmental damage.",
                "Deforestation contributes to climate change by reducing carbon sequestration.",
                "Ocean acidification is another consequence of increased atmospheric CO2.",
                "Sustainable development aims to meet present needs without compromising the future.",
                "Biodiversity loss is accelerated by changing climate and habitat destruction."
            ]
        },
        {
            "query": "quantum computing applications",
            "passages": [
                "Quantum computing uses quantum mechanical phenomena to process information.",
                "Quantum computers could revolutionize cryptography and security systems.",
                "Applications include drug discovery, financial modeling, and optimization problems.",
                "Quantum supremacy refers to quantum computers outperforming classical computers.",
                "Quantum algorithms like Shor's algorithm can factor large numbers efficiently.",
                "Quantum entanglement and superposition are key principles in quantum computing.",
                "Current quantum computers are limited by quantum decoherence and error rates.",
                "Companies like IBM, Google, and Microsoft are developing quantum technologies."
            ]
        }
    ]
    
    # Test available ranking methods
    methods = ["tfidf", "bm25"]
    
    # Check if sentence transformers are available
    try:
        from perplex_cli import SENTENCE_TRANSFORMERS_AVAILABLE
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            methods.extend(["embedding", "cross-encoder"])
            print("✅ Sentence transformers available - testing all methods")
        else:
            print("ℹ️  Sentence transformers not available - testing lexical methods only")
    except:
        print("ℹ️  Testing lexical methods only")
    
    print(f"🧪 Testing {len(methods)} ranking methods on {len(test_cases)} test cases")
    
    results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "methods_tested": methods,
            "num_test_cases": len(test_cases)
        },
        "test_cases": {},
        "performance": {}
    }
    
    # Test each method on each test case
    for case_idx, test_case in enumerate(test_cases):
        query = test_case["query"]
        passages = test_case["passages"]
        
        print(f"\n📝 Test Case {case_idx + 1}: '{query}'")
        
        case_results = {}
        
        for method in methods:
            print(f"  Testing {method}...")
            
            start_time = time.time()
            try:
                ranked_indices = rerank_passages(query, passages, top_k=5, method=method)
                end_time = time.time()
                
                execution_time = end_time - start_time
                
                # Get top 3 ranked passages
                top_passages = [passages[i] for i in ranked_indices[:3]]
                
                case_results[method] = {
                    "success": True,
                    "execution_time": execution_time,
                    "ranked_indices": ranked_indices,
                    "top_passages": top_passages,
                    "error": None
                }
                
                print(f"    ✅ {method}: {execution_time:.4f}s")
                
            except Exception as e:
                end_time = time.time()
                execution_time = end_time - start_time
                
                case_results[method] = {
                    "success": False,
                    "execution_time": execution_time,
                    "ranked_indices": [],
                    "top_passages": [],
                    "error": str(e)
                }
                
                print(f"    ❌ {method}: FAILED - {str(e)}")
        
        results["test_cases"][f"case_{case_idx + 1}"] = {
            "query": query,
            "num_passages": len(passages),
            "results": case_results
        }
    
    # Calculate performance statistics
    performance = {}
    for method in methods:
        times = []
        successes = 0
        failures = 0
        
        for case_data in results["test_cases"].values():
            result = case_data["results"].get(method, {})
            if result.get("success", False):
                times.append(result["execution_time"])
                successes += 1
            else:
                failures += 1
        
        performance[method] = {
            "success_rate": successes / (successes + failures) if (successes + failures) > 0 else 0,
            "avg_time": sum(times) / len(times) if times else 0,
            "min_time": min(times) if times else 0,
            "max_time": max(times) if times else 0,
            "total_successes": successes,
            "total_failures": failures
        }
    
    results["performance"] = performance
    
    return results

def save_results(results, output_dir="benchmark_results"):
    """Save benchmark results to files."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save full results
    results_file = output_path / f"basic_benchmark_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {results_file}")
    
    # Create summary
    print("\n📊 PERFORMANCE SUMMARY")
    print("=" * 50)
    
    for method, perf in results["performance"].items():
        print(f"{method.upper():<15} | Success: {perf['success_rate']:.1%} | "
              f"Avg Time: {perf['avg_time']:.4f}s | "
              f"Range: {perf['min_time']:.4f}-{perf['max_time']:.4f}s")
    
    # Save summary report
    report_file = output_path / f"basic_benchmark_report_{timestamp}.md"
    with open(report_file, 'w') as f:
        f.write("# Basic Ranking Methods Benchmark\n\n")
        f.write(f"**Generated:** {results['metadata']['timestamp']}\n")
        f.write(f"**Methods Tested:** {', '.join(results['metadata']['methods_tested'])}\n")
        f.write(f"**Test Cases:** {results['metadata']['num_test_cases']}\n\n")
        
        f.write("## Performance Summary\n\n")
        f.write("| Method | Success Rate | Avg Time (s) | Min Time (s) | Max Time (s) |\n")
        f.write("|--------|--------------|--------------|--------------|------------ --|\n")
        
        for method, perf in results["performance"].items():
            f.write(f"| {method} | {perf['success_rate']:.1%} | "
                   f"{perf['avg_time']:.4f} | {perf['min_time']:.4f} | "
                   f"{perf['max_time']:.4f} |\n")
        
        f.write("\n## Test Cases\n\n")
        for i, (case_key, case_data) in enumerate(results["test_cases"].items(), 1):
            f.write(f"### Test Case {i}: {case_data['query']}\n\n")
            
            for method in results['metadata']['methods_tested']:
                result = case_data["results"].get(method, {})
                if result.get("success", False):
                    f.write(f"- **{method}**: ✅ {result['execution_time']:.4f}s\n")
                    # Show top ranked passage
                    if result.get("top_passages"):
                        f.write(f"  - Top result: \"{result['top_passages'][0][:80]}...\"\n")
                else:
                    f.write(f"- **{method}**: ❌ {result.get('error', 'Unknown error')}\n")
            f.write("\n")
    
    print(f"📖 Report saved to: {report_file}")
    
    return {
        "results_file": results_file,
        "report_file": report_file
    }

def main():
    """Main function to run the basic benchmark."""
    print("🚀 Starting Basic Ranking Methods Benchmark")
    print("This tests ranking methods directly without requiring API keys")
    print("=" * 60)
    
    try:
        results = test_ranking_methods()
        if results:
            files = save_results(results)
            print(f"\n🎉 Basic benchmark completed successfully!")
            return 0
        else:
            print("\n❌ Benchmark failed")
            return 1
            
    except Exception as e:
        print(f"\n❌ Benchmark error: {e}")
        return 1

if __name__ == "__main__":
    exit(main())


