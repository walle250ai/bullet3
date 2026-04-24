from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import multiprocessing
import numpy as np


class Command:
    """Command types for worker communication."""
    RESET = 'reset'
    STEP = 'step'
    SEED = 'seed'
    CLOSE = 'close'
    GET_ATTR = 'get_attr'
    SET_ATTR = 'set_attr'
    CALL_METHOD = 'call_method'


def _worker(remote, parent_remote, env_fn, worker_index):
    """
    Worker process function.
    
    This function runs in a separate process and manages a single environment instance.
    Each worker creates its own Bullet physics server in DIRECT mode.
    
    IMPORTANT: Using 'spawn' context for cross-platform compatibility:
    - macOS from Python 3.8+ disables 'fork' by default (fork + ObjC runtime crashes)
    - 'spawn' works on Linux, macOS, and Windows
    - env_fn MUST be a module-level function (not lambda, not nested)
      to be picklable by Python's standard pickle module.
    
    Args:
        remote: Pipe endpoint for communication with parent.
        parent_remote: Parent pipe endpoint (closed in worker).
        env_fn: Module-level function that creates the environment.
                Must be picklable by standard pickle.
        worker_index: Index of this worker (for seeding, etc.)
    """
    parent_remote.close()
    env = None
    
    try:
        env = env_fn()
        
        while True:
            try:
                cmd, data = remote.recv()
            except EOFError:
                break
            
            if cmd == Command.RESET:
                observation = env.reset()
                remote.send(observation)
            
            elif cmd == Command.STEP:
                action = data
                observation, reward, done, info = env.step(action)
                remote.send((observation, reward, done, info))
            
            elif cmd == Command.SEED:
                seed = data
                if seed is not None:
                    if isinstance(seed, (list, tuple)):
                        result = env.seed(seed[0])
                    else:
                        result = env.seed(seed + worker_index)
                else:
                    result = env.seed()
                remote.send(result)
            
            elif cmd == Command.CLOSE:
                if env is not None:
                    env.close()
                remote.send(None)
                break
            
            elif cmd == Command.GET_ATTR:
                attr_name = data
                try:
                    result = getattr(env, attr_name)
                except AttributeError as e:
                    result = e
                remote.send(result)
            
            elif cmd == Command.SET_ATTR:
                attr_name, value = data
                try:
                    setattr(env, attr_name, value)
                    result = True
                except Exception as e:
                    result = e
                remote.send(result)
            
            elif cmd == Command.CALL_METHOD:
                method_name, args, kwargs = data
                try:
                    method = getattr(env, method_name)
                    result = method(*args, **kwargs)
                except Exception as e:
                    result = e
                remote.send(result)
            
            else:
                remote.send(ValueError(f"Unknown command: {cmd}"))
    
    except KeyboardInterrupt:
        print(f"Worker {worker_index} received KeyboardInterrupt")
    except Exception as e:
        print(f"Worker {worker_index} error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except:
                pass
        remote.close()


class Worker:
    """
    Manages a single worker process that runs an environment.
    
    Each Worker creates a separate process with its own Bullet physics server.
    This allows true parallelism since each process has its own p.DIRECT connection.
    
    Uses 'spawn' context by default for cross-platform compatibility:
    - Works on Linux, macOS, and Windows
    - macOS requires 'spawn' (fork is disabled since Python 3.8 due to ObjC runtime issues)
    - env_fn MUST be a module-level function (not lambda, not nested)
    
    IMPORTANT: env_fn Requirements for 'spawn' Context:
    - Must be defined at module level (not inside another function)
    - Must not be a lambda
    - Must not be a nested function (closure)
    - Must not be an instance method (unless the instance is picklable)
    
    Example of valid env_fn:
        def make_kuka_env():
            from pybullet_envs.bullet.kukaGymEnv import KukaGymEnv
            return KukaGymEnv(renders=False)
        
        worker = Worker(make_kuka_env, worker_index=0)  # OK
    
    Example of INVALID env_fn (will fail with spawn):
        def create_envs():
            make_env = lambda: KukaGymEnv()  # BAD: lambda
            worker = Worker(make_env, 0)  # Will fail in spawn context!
    
    Attributes:
        worker_index: Index of this worker.
        process: The multiprocessing Process instance.
    """
    
    def __init__(self, env_fn, worker_index, context=None):
        """
        Initialize a Worker.
        
        Args:
            env_fn: Module-level callable that creates the environment when called.
                    MUST be picklable by standard pickle (module-level function, not lambda).
            worker_index: Index of this worker (for identification).
            context: Multiprocessing context to use (optional).
                     If None, uses 'spawn' context (cross-platform compatible).
        """
        if context is None:
            context = multiprocessing.get_context('spawn')
        
        self.worker_index = worker_index
        self.parent_remote, self.child_remote = context.Pipe()
        self.process = context.Process(
            target=_worker,
            args=(self.child_remote, self.parent_remote, env_fn, worker_index)
        )
        self.process.start()
        self.child_remote.close()
        self._closed = False
    
    def reset(self):
        """Send reset command to worker."""
        self._check_closed()
        self.parent_remote.send((Command.RESET, None))
    
    def step(self, action):
        """Send step command to worker."""
        self._check_closed()
        self.parent_remote.send((Command.STEP, action))
    
    def seed(self, seed=None):
        """Send seed command to worker."""
        self._check_closed()
        self.parent_remote.send((Command.SEED, seed))
    
    def close(self):
        """Send close command to worker and join process."""
        if self._closed:
            return
        
        try:
            self.parent_remote.send((Command.CLOSE, None))
            self.parent_remote.recv()
        except (BrokenPipeError, EOFError):
            pass
        finally:
            self.parent_remote.close()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
            self._closed = True
    
    def get_attr(self, attr_name):
        """Send get_attr command to worker."""
        self._check_closed()
        self.parent_remote.send((Command.GET_ATTR, attr_name))
    
    def set_attr(self, attr_name, value):
        """Send set_attr command to worker."""
        self._check_closed()
        self.parent_remote.send((Command.SET_ATTR, (attr_name, value)))
    
    def call_method(self, method_name, *args, **kwargs):
        """Send call_method command to worker."""
        self._check_closed()
        self.parent_remote.send((Command.CALL_METHOD, (method_name, args, kwargs)))
    
    def recv(self):
        """Receive a response from the worker."""
        return self.parent_remote.recv()
    
    def poll(self, timeout=None):
        """Check if there's data available from the worker."""
        return self.parent_remote.poll(timeout)
    
    def _check_closed(self):
        """Check if the worker has been closed."""
        if self._closed:
            raise RuntimeError(f"Worker {self.worker_index} is already closed")
    
    def __del__(self):
        """Cleanup on garbage collection."""
        if not self._closed:
            try:
                self.close()
            except:
                pass
