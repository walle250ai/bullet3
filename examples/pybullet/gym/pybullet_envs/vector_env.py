from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import gym
from gym import spaces
import numpy as np


class VectorEnv(object):
    """
    Base class for vectorized environments.
    
    VectorEnv allows stepping multiple environments in parallel,
    which is useful for efficient reinforcement learning sampling.
    
    Attributes:
        num_envs: Number of parallel environments.
        observation_space: The (batched) observation space.
        action_space: The (batched) action space.
        single_observation_space: The observation space for a single env.
        single_action_space: The action space for a single env.
    """
    
    metadata = {'render.modes': ['human', 'rgb_array']}
    
    def __init__(self, num_envs, observation_space, action_space):
        """
        Initialize the VectorEnv.
        
        Args:
            num_envs: Number of parallel environments.
            observation_space: The observation space for a single environment.
            action_space: The action space for a single environment.
        """
        self.num_envs = num_envs
        self.single_observation_space = observation_space
        self.single_action_space = action_space
        
        self.observation_space = self._batch_space(observation_space, num_envs)
        self.action_space = self._batch_space(action_space, num_envs)
    
    def _batch_space(self, space, n):
        """
        Create a batched version of a space.
        
        Args:
            space: The original space (single environment).
            n: Number of environments to batch.
            
        Returns:
            A batched space (usually a Tuple or MultiDiscrete/Batch version).
        """
        if isinstance(space, spaces.Box):
            low = np.repeat(space.low[np.newaxis, ...], n, axis=0)
            high = np.repeat(space.high[np.newaxis, ...], n, axis=0)
            return spaces.Box(low=low, high=high, dtype=space.dtype)
        elif isinstance(space, spaces.Discrete):
            return spaces.MultiDiscrete([space.n] * n)
        elif isinstance(space, spaces.MultiDiscrete):
            return spaces.MultiDiscrete([space.nvec for _ in range(n)])
        elif isinstance(space, spaces.Tuple):
            return spaces.Tuple([self._batch_space(s, n) for s in space.spaces])
        elif isinstance(space, spaces.Dict):
            return spaces.Dict({k: self._batch_space(s, n) for k, s in space.spaces.items()})
        else:
            raise NotImplementedError(f"Batching not implemented for space type: {type(space)}")
    
    def reset(self):
        """
        Reset all environments.
        
        Returns:
            Batch of observations from all environments.
        """
        raise NotImplementedError
    
    def step(self, actions):
        """
        Step all environments with the given actions.
        
        Args:
            actions: Batch of actions (one per environment).
            
        Returns:
            Tuple of (observations, rewards, dones, infos)
        """
        raise NotImplementedError
    
    def close(self):
        """
        Close all environments and clean up resources.
        """
        raise NotImplementedError
    
    def seed(self, seed=None):
        """
        Set the seed for all environments.
        
        Args:
            seed: Seed or list of seeds (one per environment).
            
        Returns:
            List of seeds used for each environment.
        """
        raise NotImplementedError
    
    def render(self, mode='human'):
        """
        Render the environments.
        
        Note: VectorEnv rendering behavior depends on the implementation.
        Some implementations may render only the first environment.
        
        Args:
            mode: Render mode.
            
        Returns:
            Rendered output if applicable.
        """
        raise NotImplementedError
    
    def get_attr(self, attr_name, indices=None):
        """
        Get an attribute from the environments.
        
        Args:
            attr_name: Name of the attribute to get.
            indices: Indices of environments to get from (None for all).
            
        Returns:
            List of attribute values.
        """
        raise NotImplementedError
    
    def set_attr(self, attr_name, value, indices=None):
        """
        Set an attribute on the environments.
        
        Args:
            attr_name: Name of the attribute to set.
            value: Value to set (if list, must match indices length).
            indices: Indices of environments to set (None for all).
        """
        raise NotImplementedError
    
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
        raise NotImplementedError
