#!/usr/bin/env python3
"""
Benchmarking script for different ranking methods in Perplexity CLI.
Tests TF-IDF, BM25, embedding, and cross-encoder ranking approaches.
"""

import os
import json
import time
import asyncio
import subprocess
from datetime import datetime
from typing import Dict, List, Any
from pathlib import Path

class PerplexityBenchmark:
    def __init__(self, output_dir: str = "benchmark_results", config_path: str = "config.json"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.config_path = config_path
        
        # Load configuration to determine which methods to test
        self.config = self.load_config()
        
        # Test queries covering different domains and complexity (reduced for faster testing)
        self.test_queries = [
            "What are the key differences between OLED and QLED TVs?",
            "What is the difference between machine learning and deep learning?",
            "How do solar panels work and what is their efficiency?"
        ]
        
        # Get enabled ranking methods from config
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:         self.rankers = self.get_enabled_rankers()
        
        # Results storage
        self.results = {}
        
    def load_config(self) -> Dict:
        """Load configuration from JSON file."""
        config_file = Path(self.config_path)
        if not config_file.exists():
            print(f"⚠️  Config file {self.config_path} not found, using all methods")
            return {
                "ranking_methods": {
                    "tfidf": {"enabled": True},
                    "bm25": {"enabled": True},
                    "embedding": {"enabled": True},
                    "cross-encoder": {"enabled": True}
                }
            }
        
        try:
            with open(config_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Error loading config: {e}, using all methods")
            return {
                "ranking_methods": {
                    "tfidf": {"enabled": True},
                    "bm25": {"enabled": True},
                    "embedding": {"enabled": True},
                    "cross-encoder": {"enabled": True}
                }
            }
    
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:     def get_enabled_rankers(self) -> List[str]:
        """Get list of enabled ranking methods from configuration."""
        enabled = []
        for method, settings in self.config.get("ranking_methods", {}).items():
            if settings.get("enabled", False):
                enabled.append(method)
        
        if not enabled:
            print("⚠️  No ranking methods enabled in config, defaulting to all")
            return ["tfidf", "bm25", "embedding", "cross-encoder"]
        
        return enabled
        
    def run_single_query(self, query: str, ranker: str) -> Dict[str, Any]:
        """Run a single query with specified ranker and return results."""
        print(f"  Testing {ranker} ranking...")
        
        # Create trace filename
        safe_query = "".join(c for c in query[:50] if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_query = safe_query.replace(' ', '_')
        trace_file = self.output_dir / f"trace_{ranker}_{safe_query}.json"
        
        # Run the CLI command
        cmd = [
            "python3", "perplex_cli.py", query,
            "--ranker", ranker,
            "--trace", str(trace_file),
            "--config-path", self.config_path,
            "--seed", "42"  # For reproducibility
        ]
        
        start_time = time.time()
        
        try:
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=300  # 5 minute timeout
            )
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            # Load trace data if available
            trace_data = None
            if trace_file.exists():
                with open(trace_file, 'r') as f:
                    trace_data = json.load(f)
            
            return {
                "success": result.returncode == 0,
                "execution_time": execution_time,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "trace_file": str(trace_file),
                "trace_data": trace_data,
                "command": " ".join(cmd)
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "execution_time": 300,
                "stdout": "",
                "stderr": "Command timed out after 5 minutes",
                "trace_file": str(trace_file),
                "trace_data": None,
                "command": " ".join(cmd)
            }
        except Exception as e:
            return {
                "success": False,
                "execution_time": 0,
                "stdout": "",
                "stderr": str(e),
                "trace_file": str(trace_file),
                "trace_data": None,
                "command": " ".join(cmd)
            }
    
    def run_benchmark(self) -> Dict[str, Any]:
        """Run complete benchmark across all queries and rankers."""
        print("🚀 Starting Perplexity CLI Ranking Benchmark")
        print(f"📊 Testing {len(self.test_queries)} queries with {len(self.rankers)} ranking methods")
        print(f"💾 Results will be saved to: {self.output_dir}")
        print("=" * 60)
        
        benchmark_start = time.time()
        results = {
            "metadata": {
                "start_time": datetime.now().isoformat(),
                "num_queries": len(self.test_queries),
                "num_rankers": len(self.rankers),
                "rankers": self.rankers,
                "output_dir": str(self.output_dir)
            },
            "queries": {},
            "summary": {}
        }
        
        # Test each query with each ranker
        for i, query in enumerate(self.test_queries, 1):
            print(f"\n📝 Query {i}/{len(self.test_queries)}: {query[:60]}...")
            
            query_results = {}
            
            for ranker in self.rankers:
                result = self.run_single_query(query, ranker)
                query_results[ranker] = result
                
                if result["success"]:
                    print(f"    ✅ {ranker}: {result['execution_time']:.2f}s")
                else:
                    print(f"    ❌ {ranker}: FAILED - {result['stderr'][:100]}")
            
            results["queries"][query] = query_results
        
        benchmark_end = time.time()
        total_time = benchmark_end - benchmark_start
        
        # Generate summary statistics
        summary = self.generate_summary(results)
        results["summary"] = summary
        results["metadata"]["end_time"] = datetime.now().isoformat()
        results["metadata"]["total_execution_time"] = total_time
        
        print("\n" + "=" * 60)
        print("📈 BENCHMARK SUMMARY")
        print("=" * 60)
        
        for ranker in self.rankers:
            stats = summary[ranker]
            print(f"{ranker.upper():<15} | Success: {stats['success_rate']:.1%} | "
                  f"Avg Time: {stats['avg_time']:.2f}s | "
                  f"Total: {stats['total_time']:.2f}s")
        
        print(f"\n🕒 Total benchmark time: {total_time:.2f} seconds")
        
        return results
    
    def generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary statistics from benchmark results."""
        summary = {}
        
        for ranker in self.rankers:
            times = []
            successes = 0
            failures = 0
            
            for query_results in results["queries"].values():
                result = query_results[ranker]
                if result["success"]:
                    times.append(result["execution_time"])
                    successes += 1
                else:
                    failures += 1
            
            summary[ranker] = {
                "successes": successes,
                "failures": failures,
                "success_rate": successes / (successes + failures) if (successes + failures) > 0 else 0,
                "avg_time": sum(times) / len(times) if times else 0,
                "min_time": min(times) if times else 0,
                "max_time": max(times) if times else 0,
                "total_time": sum(times)
            }
        
        return summary
    
    def save_results(self, results: Dict[str, Any]):
        """Save benchmark results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save full results
        results_file = self.output_dir / f"benchmark_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"💾 Full results saved to: {results_file}")
        
        # Save summary CSV
        summary_file = self.output_dir / f"benchmark_summary_{timestamp}.csv"
        with open(summary_file, 'w') as f:
            f.write("ranker,success_rate,avg_time_s,min_time_s,max_time_s,total_time_s,successes,failures\n")
            for ranker, stats in results["summary"].items():
                f.write(f"{ranker},{stats['success_rate']:.3f},{stats['avg_time']:.2f},"
                       f"{stats['min_time']:.2f},{stats['max_time']:.2f},{stats['total_time']:.2f},"
                       f"{stats['successes']},{stats['failures']}\n")
        print(f"📊 Summary CSV saved to: {summary_file}")
        
        # Save README with analysis
        readme_file = self.output_dir / f"README_{timestamp}.md"
        self.save_analysis_readme(readme_file, results)
        print(f"📖 Analysis README saved to: {readme_file}")
        
        return {
            "results_file": results_file,
            "summary_file": summary_file,
            "readme_file": readme_file
        }
    
    def save_analysis_readme(self, readme_file: Path, results: Dict[str, Any]):
        """Save analysis README with insights."""
        with open(readme_file, 'w') as f:
            f.write(f"# Perplexity CLI Ranking Benchmark Results\n\n")
            f.write(f"**Generated:** {results['metadata']['start_time']}\n")
            f.write(f"**Total Execution Time:** {results['metadata']['total_execution_time']:.2f} seconds\n")
            f.write(f"**Queries Tested:** {results['metadata']['num_queries']}\n")
            f.write(f"**Ranking Methods:** {', '.join(results['metadata']['rankers'])}\n\n")
            
            f.write("## Summary Statistics\n\n")
            f.write("| Ranker | Success Rate | Avg Time (s) | Min Time (s) | Max Time (s) | Total Time (s) |\n")
            f.write("|--------|--------------|--------------|--------------|--------------|----------------|\n")
            
            for ranker, stats in results["summary"].items():
                f.write(f"| {ranker} | {stats['success_rate']:.1%} | "
                       f"{stats['avg_time']:.2f} | {stats['min_time']:.2f} | "
                       f"{stats['max_time']:.2f} | {stats['total_time']:.2f} |\n")
            
            f.write("\n## Analysis\n\n")
            
            # Find fastest and most reliable
            by_speed = sorted(results["summary"].items(), key=lambda x: x[1]["avg_time"])
            by_reliability = sorted(results["summary"].items(), key=lambda x: x[1]["success_rate"], reverse=True)
            
            f.write(f"- **Fastest Method:** {by_speed[0][0]} ({by_speed[0][1]['avg_time']:.2f}s average)\n")
            f.write(f"- **Most Reliable:** {by_reliability[0][0]} ({by_reliability[0][1]['success_rate']:.1%} success rate)\n")
            
            f.write("\n## Test Queries\n\n")
            for i, query in enumerate(results["metadata"]["rankers"], 1):
                f.write(f"{i}. {query}\n")
            
            f.write("\n## Files\n\n")
            f.write("- Individual trace files for each query-ranker combination\n")
            f.write("- Full benchmark results JSON\n")
            f.write("- Summary statistics CSV\n")

def main():
    """Run the benchmark."""
    # Check if we have required environment variables
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ Missing OPENAI_API_KEY environment variable")
        return 1
    
    if not os.environ.get("SERPAPI_API_KEY"):
        print("❌ Missing SERPAPI_API_KEY environment variable")
        return 1
    
    # Initialize and run benchmark
    benchmark = PerplexityBenchmark(config_path="config.json")
    
    try:
        results = benchmark.run_benchmark()
        file_info = benchmark.save_results(results)
        
        print("\n🎉 Benchmark completed successfully!")
        print(f"📁 All results saved to: {benchmark.output_dir}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⚠️  Benchmark interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())
