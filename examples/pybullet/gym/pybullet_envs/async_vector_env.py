from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import multiprocessing
import numpy as np
from .vector_env import VectorEnv
from .worker import Worker


class AsyncVectorEnv(VectorEnv):
    """
    Vectorized environment that runs multiple environments in parallel
    using separate processes with multiprocessing.
    
    Each environment runs in its own process with its own Bullet physics
    server (p.DIRECT connection), enabling true parallelism.
    
    This implementation uses an asynchronous model where commands can be
    sent to all workers immediately, and results can be collected later.
    
    IMPORTANT: Using 'spawn' context for cross-platform compatibility:
    - Works on Linux, macOS, and Windows
    - macOS from Python 3.8+ disables 'fork' by default (fork + ObjC runtime crashes)
    - env_fn MUST be a module-level function (not lambda, not nested)
      to be picklable by Python's standard pickle module.
    
    Example:
        >>> def make_env():
        ...     from pybullet_envs.bullet.kukaGymEnv import KukaGymEnv
        ...     return KukaGymEnv(renders=False)
        >>> envs = AsyncVectorEnv([make_env for _ in range(8)])
        >>> observations = envs.reset()
        >>> actions = np.random.uniform(-1, 1, (8, 3))
        >>> observations, rewards, dones, infos = envs.step(actions)
        >>> envs.close()
    
    Attributes:
        num_envs: Number of parallel environments.
        workers: List of Worker instances.
        waiting: Whether an async operation has been called but results not collected.
    """
    
    def __init__(self, env_fns, context=None):
        """
        Initialize the AsyncVectorEnv.
        
        Args:
            env_fns: List of callable functions that create environments.
                     Each function should return a Gym environment when called.
                     Must be defined at module level (not lambda, not nested).
            context: Multiprocessing context to use (optional).
                     If None, uses 'spawn' context (cross-platform compatible).
        """
        if not env_fns:
            raise ValueError("env_fns must be a non-empty list of callables")
        
        self.num_envs = len(env_fns)
        self._env_fns = env_fns
        
        if context is None:
            context = multiprocessing.get_context('spawn')
        self._context = context
        
        self._observation_space = None
        self._action_space = None
        
        first_env = env_fns[0]()
        try:
            single_observation_space = first_env.observation_space
            single_action_space = first_env.action_space
        finally:
            if hasattr(first_env, 'close'):
                first_env.close()
        
        super(AsyncVectorEnv, self).__init__(
            num_envs=self.num_envs,
            observation_space=single_observation_space,
            action_space=single_action_space
        )
        
        self.workers = []
        for i, env_fn in enumerate(env_fns):
            worker = Worker(env_fn, worker_index=i, context=context)
            self.workers.append(worker)
        
        self.waiting = False
        self._waiting_type = None
        self._waiting_indices = None
        self._closed = False
        
        self._seeded = False
        self.seed()
    
    def _wait_any(self):
        """
        Internal method to wait for any pending async operation.
        
        Determines whether we're waiting for step or reset results
        and calls the appropriate wait method.
        """
        if not self.waiting:
            return
        
        if self._waiting_type == 'step':
            return self._wait_step()
        elif self._waiting_type == 'reset':
            return self._wait_reset()
        else:
            self.waiting = False
            self._waiting_type = None
            self._waiting_indices = None
    
    def _wait_reset(self):
        """
        Internal method to wait for reset results from workers.
        
        Only waits for the workers specified in _waiting_indices.
        """
        if self._waiting_indices is None:
            indices = list(range(self.num_envs))
        else:
            indices = self._waiting_indices
        
        results = []
        for idx in indices:
            result = self.workers[idx].recv()
            results.append(result)
        
        self.waiting = False
        self._waiting_type = None
        self._waiting_indices = None
        
        return self._stack_observations(results)
    
    def _wait_step(self):
        """
        Internal method to wait for step results from all workers.
        """
        observations = []
        rewards = []
        dones = []
        infos = []
        
        for worker in self.workers:
            obs, rew, done, info = worker.recv()
            observations.append(obs)
            rewards.append(rew)
            dones.append(done)
            infos.append(info)
        
        self.waiting = False
        self._waiting_type = None
        self._waiting_indices = None
        
        return (
            self._stack_observations(observations),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            tuple(infos)
        )
    
    def reset(self, indices=None):
        """
        Reset all environments (or a subset).
        
        Args:
            indices: Optional list of indices to reset. If None, reset all.
            
        Returns:
            Batch of observations from reset environments.
            If indices is None, shape is (num_envs, *obs_shape).
            If indices is provided, shape is (len(indices), *obs_shape).
        """
        self._assert_not_closed()
        
        if indices is None:
            indices = list(range(self.num_envs))
        
        if self.waiting:
            self._wait_any()
        
        for idx in indices:
            self.workers[idx].reset()
        
        results = []
        for idx in indices:
            result = self.workers[idx].recv()
            results.append(result)
        
        return self._stack_observations(results)
    
    def reset_async(self, indices=None):
        """
        Asynchronously send reset commands without waiting for results.
        
        Call reset_wait() to collect the results.
        
        Args:
            indices: Optional list of indices to reset. If None, reset all.
        """
        self._assert_not_closed()
        
        if indices is None:
            indices = list(range(self.num_envs))
        
        if self.waiting:
            self._wait_any()
        
        for idx in indices:
            self.workers[idx].reset()
        
        self.waiting = True
        self._waiting_type = 'reset'
        self._waiting_indices = list(indices)
    
    def reset_wait(self, indices=None):
        """
        Wait for and collect results from reset_async().
        
        Args:
            indices: Ignored - uses the indices from the last reset_async call.
            
        Returns:
            Batch of observations.
        """
        self._assert_not_closed()
        
        if not self.waiting:
            raise RuntimeError("reset_wait() called without preceding reset_async()")
        
        if self._waiting_type != 'reset':
            raise RuntimeError(f"reset_wait() called but waiting for {self._waiting_type}")
        
        return self._wait_reset()
    
    def step(self, actions):
        """
        Step all environments with the given actions.
        
        Args:
            actions: Batch of actions. Shape should be (num_envs, *action_shape).
            
        Returns:
            Tuple of (observations, rewards, dones, infos):
                - observations: Batch of observations (num_envs, *obs_shape)
                - rewards: Batch of rewards (num_envs,)
                - dones: Batch of done flags (num_envs,)
                - infos: Tuple of info dicts, one per environment
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        for i, action in enumerate(actions):
            self.workers[i].step(action)
        
        return self._wait_step()
    
    def step_async(self, actions):
        """
        Asynchronously send step commands without waiting for results.
        
        Call step_wait() to collect the results.
        
        Args:
            actions: Batch of actions. Shape should be (num_envs, *action_shape).
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        for i, action in enumerate(actions):
            self.workers[i].step(action)
        
        self.waiting = True
        self._waiting_type = 'step'
        self._waiting_indices = None
    
    def step_wait(self):
        """
        Wait for and collect results from step_async().
        
        Returns:
            Tuple of (observations, rewards, dones, infos).
        """
        self._assert_not_closed()
        
        if not self.waiting:
            raise RuntimeError("step_wait() called without preceding step_async()")
        
        if self._waiting_type != 'step':
            raise RuntimeError(f"step_wait() called but waiting for {self._waiting_type}")
        
        return self._wait_step()
    
    def seed(self, seed=None):
        """
        Set the seed for all environments.
        
        Args:
            seed: Base seed or list of seeds.
                  If a single int, seeds are seed + worker_index.
                  If a list, must have length num_envs.
            
        Returns:
            List of seeds used for each environment.
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        seeds = []
        if isinstance(seed, (list, tuple)):
            if len(seed) != self.num_envs:
                raise ValueError(f"Seed list length {len(seed)} != num_envs {self.num_envs}")
            for i, s in enumerate(seed):
                self.workers[i].seed(s)
                seeds.append(self.workers[i].recv())
        else:
            for i, worker in enumerate(self.workers):
                worker.seed(seed)
                seeds.append(worker.recv())
        
        self._seeded = True
        return seeds
    
    def close(self):
        """
        Close all environments and worker processes.
        """
        if self._closed:
            return
        
        if self.waiting:
            try:
                self._wait_any()
            except:
                pass
        
        for worker in self.workers:
            try:
                worker.close()
            except:
                pass
        
        self._closed = True
    
    def render(self, mode='human'):
        """
        Render the first environment.
        
        Note: Rendering in AsyncVectorEnv is limited because workers run
        in separate processes. This method renders only the first environment.
        
        Args:
            mode: Render mode.
            
        Returns:
            Rendered output if mode is 'rgb_array'.
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        self.workers[0].call_method('render', mode=mode)
        return self.workers[0].recv()
    
    def get_attr(self, attr_name, indices=None):
        """
        Get an attribute from the environments.
        
        Args:
            attr_name: Name of the attribute to get.
            indices: Indices of environments to get from (None for all).
            
        Returns:
            List of attribute values.
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        if indices is None:
            indices = list(range(self.num_envs))
        
        for idx in indices:
            self.workers[idx].get_attr(attr_name)
        
        results = []
        for idx in indices:
            result = self.workers[idx].recv()
            if isinstance(result, Exception):
                raise result
            results.append(result)
        
        return results
    
    def set_attr(self, attr_name, value, indices=None):
        """
        Set an attribute on the environments.
        
        Args:
            attr_name: Name of the attribute to set.
            value: Value to set. If indices is None, same value is set
                   on all environments. Can be a list matching indices length.
            indices: Indices of environments to set (None for all).
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        if indices is None:
            indices = list(range(self.num_envs))
        
        values = value if isinstance(value, (list, tuple)) else [value] * len(indices)
        if len(values) != len(indices):
            raise ValueError(f"Values length {len(values)} != indices length {len(indices)}")
        
        for idx, val in zip(indices, values):
            self.workers[idx].set_attr(attr_name, val)
        
        for idx in indices:
            result = self.workers[idx].recv()
            if isinstance(result, Exception):
                raise result
    
    def call_method(self, method_name, *method_args, indices=None, **method_kwargs):
        """
        Call a method on the environments.
        
        Args:
            method_name: Name of the method to call.
            *method_args: Positional arguments to pass to the method.
            indices: Indices of environments to call on (None for all).
            **method_kwargs: Keyword arguments to pass to the method.
            
        Returns:
            List of method return values.
        """
        self._assert_not_closed()
        
        if self.waiting:
            self._wait_any()
        
        if indices is None:
            indices = list(range(self.num_envs))
        
        for idx in indices:
            self.workers[idx].call_method(method_name, *method_args, **method_kwargs)
        
        results = []
        for idx in indices:
            result = self.workers[idx].recv()
            if isinstance(result, Exception):
                raise result
            results.append(result)
        
        return results
    
    def _stack_observations(self, observations):
        """
        Stack observations into a batch.
        
        Args:
            observations: List of observations from each environment.
            
        Returns:
            Stacked/batched observations.
        """
        first_obs = observations[0]
        
        if isinstance(first_obs, np.ndarray):
            return np.stack(observations)
        elif isinstance(first_obs, (int, float, bool)):
            return np.array(observations)
        elif isinstance(first_obs, dict):
            return {
                key: np.stack([obs[key] for obs in observations])
                for key in first_obs
            }
        elif isinstance(first_obs, tuple):
            return tuple(
                np.stack([obs[i] for obs in observations])
                for i in range(len(first_obs))
            )
        else:
            return np.stack([np.asarray(obs) for obs in observations])
    
    def _assert_not_closed(self):
        """Check if the environment has been closed."""
        if self._closed:
            raise RuntimeError("AsyncVectorEnv has been closed")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures proper cleanup."""
        self.close()
    
    def __del__(self):
        """Garbage collection cleanup."""
        if not self._closed:
            try:
                self.close()
            except:
                pass
