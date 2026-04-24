"""
Example: Using AsyncVectorEnv with KukaGymEnv for parallel sampling.

This example demonstrates how to use the VectorEnv implementation
to run multiple KukaGraspEnv instances in parallel, improving
sampling efficiency for reinforcement learning.

Key features demonstrated:
1. Creating 8 parallel Kuka environments with AsyncVectorEnv
2. Batch reset() and step() operations
3. Performance comparison between sequential and vectorized environments
4. Async step_async() / step_wait() pattern for further optimization
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import sys
import os
import time
import numpy as np

currentdir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, currentdir)
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

from pybullet_envs.bullet.kukaGymEnv import KukaGymEnv
from async_vector_env import AsyncVectorEnv


def make_kuka_env(renders=False, isDiscrete=False, maxSteps=1000):
    """
    Factory function to create a KukaGymEnv instance.
    
    IMPORTANT: This function must be defined at module level (not inside
    another function) so that it can be pickled by cloudpickle for
    multiprocessing spawn context.
    
    Args:
        renders: Whether to enable GUI rendering.
        isDiscrete: Whether to use discrete action space.
        maxSteps: Maximum steps per episode.
        
    Returns:
        KukaGymEnv instance.
    """
    import pybullet_data
    return KukaGymEnv(
        urdfRoot=pybullet_data.getDataPath(),
        renders=renders,
        isDiscrete=isDiscrete,
        maxSteps=maxSteps
    )


def demo_basic_usage(num_envs=8, num_steps=100):
    """
    Demonstrate basic usage of AsyncVectorEnv with KukaGymEnv.
    
    Args:
        num_envs: Number of parallel environments.
        num_steps: Number of steps to run.
    """
    print("=" * 60)
    print(f"Basic AsyncVectorEnv Demo with {num_envs} KukaGymEnv instances")
    print("=" * 60)
    
    env_fns = [make_kuka_env for _ in range(num_envs)]
    
    print(f"\nCreating {num_envs} parallel environments...")
    start_time = time.time()
    
    with AsyncVectorEnv(env_fns) as envs:
        create_time = time.time() - start_time
        print(f"  Created in {create_time:.2f}s")
        
        print(f"\nEnvironment info:")
        print(f"  num_envs: {envs.num_envs}")
        print(f"  single_observation_space: {envs.single_observation_space}")
        print(f"  single_action_space: {envs.single_action_space}")
        print(f"  observation_space (batched): {envs.observation_space}")
        print(f"  action_space (batched): {envs.action_space}")
        
        print(f"\nStep 1: Reset all environments...")
        start_time = time.time()
        observations = envs.reset()
        reset_time = time.time() - start_time
        print(f"  Observations shape: {observations.shape}")
        print(f"  Reset time: {reset_time:.3f}s")
        
        print(f"\nStep 2: Running {num_steps} steps with random actions...")
        total_rewards = np.zeros(num_envs)
        step_times = []
        
        for step in range(num_steps):
            actions = np.random.uniform(-1, 1, (num_envs, 3))
            
            start_time = time.time()
            observations, rewards, dones, infos = envs.step(actions)
            step_time = time.time() - start_time
            step_times.append(step_time)
            
            total_rewards += rewards
            
            if step % 20 == 0 or step == num_steps - 1:
                print(f"  Step {step + 1}/{num_steps}: "
                      f"rewards=[{rewards[0]:.2f}, {rewards[1]:.2f}, ...], "
                      f"dones={dones.any()}, "
                      f"step_time={step_time*1000:.1f}ms")
            
            if dones.any():
                pass
        
        avg_step_time = np.mean(step_times)
        print(f"\n  Average step time: {avg_step_time*1000:.1f}ms")
        print(f"  Steps per second: {1/avg_step_time:.1f}")
        print(f"  Total transitions: {num_envs * num_steps}")
        print(f"  Mean cumulative reward: {total_rewards.mean():.2f}")
        
        print(f"\nStep 3: Testing get_attr/set_attr...")
        maxSteps_values = envs.get_attr('_maxSteps')
        print(f"  _maxSteps from all envs: {maxSteps_values}")
        
        print(f"\nStep 4: Testing call_method...")
        try:
            action_space_samples = envs.call_method('action_space.sample')
            print(f"  action_space.sample() results shapes: {[a.shape for a in action_space_samples]}")
        except Exception as e:
            print(f"  Note: action_space.sample may not be pickle-safe: {e}")
        
        print(f"\nStep 5: Resetting only specific indices (envs 0, 2, 4)...")
        partial_obs = envs.reset(indices=[0, 2, 4])
        print(f"  Partial observations shape: {partial_obs.shape}")
        
        print(f"\nClosing environments...")
    
    print("\n" + "=" * 60)
    print("Basic Demo Complete!")
    print("=" * 60)


def demo_async_pattern(num_envs=8, num_steps=100):
    """
    Demonstrate the async step_async() / step_wait() pattern.
    
    This pattern allows you to overlap computation (e.g., policy inference)
    with environment stepping.
    
    Args:
        num_envs: Number of parallel environments.
        num_steps: Number of steps to run.
    """
    print("\n" + "=" * 60)
    print("Async step_async() / step_wait() Pattern Demo")
    print("=" * 60)
    
    print("""
The async pattern allows:
1. Send step commands to all workers (non-blocking)
2. Do other work (e.g., policy inference on GPU)
3. Wait for results when ready

This is particularly useful when:
- Using GPU for policy inference (can overlap GPU <-> CPU)
- Environments have variable step times
""")
    
    env_fns = [make_kuka_env for _ in range(num_envs)]
    
    with AsyncVectorEnv(env_fns) as envs:
        print(f"\nInitial reset...")
        observations = envs.reset()
        print(f"  Observations shape: {observations.shape}")
        
        print(f"\nRunning {num_steps} steps with async pattern...")
        step_times_async = []
        step_times_sync = []
        
        for step in range(num_steps):
            actions = np.random.uniform(-1, 1, (num_envs, 3))
            
            start_time = time.time()
            envs.step_async(actions)
            send_time = time.time() - start_time
            
            simulated_policy_time = 0.001
            time.sleep(simulated_policy_time)
            
            start_time = time.time()
            observations, rewards, dones, infos = envs.step_wait()
            wait_time = time.time() - start_time
            
            total_async = send_time + wait_time
            
            start_time = time.time()
            _, _, _, _ = envs.step(actions)
            sync_time = time.time() - start_time
            
            step_times_async.append(total_async)
            step_times_sync.append(sync_time)
            
            if step % 20 == 0 or step == num_steps - 1:
                print(f"  Step {step + 1}: "
                      f"async_send={send_time*1000:.1f}ms, "
                      f"async_wait={wait_time*1000:.1f}ms, "
                      f"sync={sync_time*1000:.1f}ms")
        
        print(f"\n  Async avg: {np.mean(step_times_async)*1000:.1f}ms/step")
        print(f"  Sync avg:  {np.mean(step_times_sync)*1000:.1f}ms/step")
        print(f"  (Note: Differences depend on environment and policy computation time)")


def compare_performance(num_envs=8, num_episodes=3, steps_per_episode=50):
    """
    Compare performance between sequential and vectorized environments.
    
    Args:
        num_envs: Number of environments to compare.
        num_episodes: Number of episodes to run.
        steps_per_episode: Steps per episode.
    """
    print("\n" + "=" * 60)
    print("Performance Comparison: Sequential vs Vectorized")
    print("=" * 60)
    
    total_transitions = num_envs * num_episodes * steps_per_episode
    print(f"\nTotal transitions to collect: {total_transitions}")
    
    print(f"\n--- Sequential (single environment, looped) ---")
    sequential_times = []
    
    seq_env = make_kuka_env()
    try:
        for episode in range(num_episodes):
            seq_env.reset()
            episode_start = time.time()
            
            for step in range(steps_per_episode * num_envs // num_episodes):
                action = np.random.uniform(-1, 1, 3)
                _, _, done, _ = seq_env.step(action)
                if done:
                    seq_env.reset()
            
            episode_time = time.time() - episode_start
            sequential_times.append(episode_time)
            print(f"  Episode {episode + 1}: {episode_time:.3f}s")
    finally:
        seq_env.close()
    
    sequential_total = sum(sequential_times)
    sequential_sps = total_transitions / sequential_total
    print(f"\n  Total time: {sequential_total:.3f}s")
    print(f"  Transitions/sec: {sequential_sps:.1f}")
    
    print(f"\n--- Vectorized ({num_envs} parallel environments) ---")
    env_fns = [make_kuka_env for _ in range(num_envs)]
    
    with AsyncVectorEnv(env_fns) as envs:
        vector_times = []
        
        for episode in range(num_episodes):
            envs.reset()
            episode_start = time.time()
            
            for step in range(steps_per_episode):
                actions = np.random.uniform(-1, 1, (num_envs, 3))
                _, _, dones, _ = envs.step(actions)
                if dones.any():
                    reset_indices = np.where(dones)[0].tolist()
                    if reset_indices:
                        envs.reset(indices=reset_indices)
            
            episode_time = time.time() - episode_start
            vector_times.append(episode_time)
            print(f"  Episode {episode + 1}: {episode_time:.3f}s")
    
    vector_total = sum(vector_times)
    vector_sps = total_transitions / vector_total
    print(f"\n  Total time: {vector_total:.3f}s")
    print(f"  Transitions/sec: {vector_sps:.1f}")
    
    speedup = sequential_sps / vector_sps if vector_sps > 0 else 0
    print(f"\n--- Summary ---")
    print(f"  Sequential: {sequential_sps:.1f} transitions/sec")
    print(f"  Vectorized: {vector_sps:.1f} transitions/sec")
    print(f"  Speedup: {speedup:.2f}x")
    
    if speedup > 1:
        print(f"  Vectorized is {speedup:.1f}x FASTER!")
    else:
        print(f"  Note: For simple environments, multiprocessing overhead may exceed benefits.")
        print(f"        Try with more complex environments or larger num_envs.")


def main():
    """Run all demos."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='VectorEnv Demo with KukaGymEnv',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python example_kuka_vector.py --basic
  python example_kuka_vector.py --async --num-envs 4
  python example_kuka_vector.py --performance --num-envs 8
        """
    )
    
    parser.add_argument('--num-envs', type=int, default=8,
                        help='Number of parallel environments (default: 8)')
    parser.add_argument('--basic', action='store_true',
                        help='Run basic usage demo')
    parser.add_argument('--async', dest='async_demo', action='store_true',
                        help='Run async pattern demo')
    parser.add_argument('--performance', action='store_true',
                        help='Run performance comparison')
    parser.add_argument('--all', action='store_true',
                        help='Run all demos')
    
    args = parser.parse_args()
    
    if args.all or (not args.basic and not args.async_demo and not args.performance):
        args.basic = True
        args.async_demo = True
        args.performance = True
    
    if args.basic:
        demo_basic_usage(num_envs=args.num_envs, num_steps=100)
    
    if args.async_demo:
        demo_async_pattern(num_envs=args.num_envs, num_steps=50)
    
    if args.performance:
        compare_performance(num_envs=args.num_envs, num_episodes=2, steps_per_episode=30)
    
    print("\n" + "=" * 60)
    print("All demos complete!")
    print("=" * 60)
    print("""
Usage Tips:
1. Use AsyncVectorEnv with context manager (with statement)
2. Each worker has its own Bullet physics server (p.DIRECT)
3. Environment factory functions must be picklable
4. Use step_async()/step_wait() to overlap policy computation
5. Performance gains depend on environment complexity
""")


if __name__ == '__main__':
    main()
