# Schedule-Free公式実装のwarperを使用
import torch


class ScheduleFreeWrapper:
    def __init__(
        self,
        base: torch.optim.Optimizer,
        weight_decay_at_y: float = 0.0,
        momentum: float = 0.9,
        weight_lr_power: float = 2.0,
        r: float = 0.0,
    ):
        self.base = base
        self.weight_decay_at_y = weight_decay_at_y
        self.momentum = momentum
        self.weight_lr_power = weight_lr_power
        self.r = r
        self.train_mode = False
        self.state = {}

    @property
    def param_groups(self):
        return self.base.param_groups

    def add_param_group(self, param_group):
        return self.base.add_param_group(param_group)

    def zero_grad(self, set_to_none=True):
        return self.base.zero_grad(set_to_none=set_to_none)

    def _parameters_by_checkpoint_id(self, saved_groups):
        return {
            param_id: param
            for group, saved in zip(self.param_groups, saved_groups, strict=True)
            for param, param_id in zip(group["params"], saved["params"], strict=True)
        }

    def state_dict(self):
        checkpoint = self.base.state_dict()
        # Keep the flat x/y/z checkpoint layout used by the reference wrapper.
        states = dict(checkpoint["state"])
        for param_id, param in self._parameters_by_checkpoint_id(
            checkpoint["param_groups"]
        ).items():
            if param in self.state:
                states[param_id] = {**states.get(param_id, {}), **self.state[param]}
        return {**checkpoint, "state": states}

    def load_state_dict(self, state_dict):
        """Load wrapper and base buffers independently.

        For a legacy checkpoint with only z, load the model weights saved in
        eval mode (x) before loading this optimizer checkpoint.
        """
        params = self._parameters_by_checkpoint_id(state_dict["param_groups"])
        base_states = dict(state_dict["state"])
        wrapper_states = {}
        for param_id, param in params.items():
            stored = base_states.get(param_id, {})
            if "z" not in stored:
                continue
            buffers = {
                key: stored[key].detach().to(
                    device=param.device, dtype=param.dtype, copy=True
                )
                for key in ("x", "y", "z")
                if key in stored
            }
            if "x" not in buffers:
                buffers["x"] = param.detach().clone()
            if "y" not in buffers:
                buffers["y"] = buffers["x"].lerp(buffers["z"], 1.0 - self.momentum)
            wrapper_states[param] = buffers
            base_state = {
                key: value for key, value in stored.items() if key not in buffers
            }
            if base_state:
                base_states[param_id] = base_state
            else:
                del base_states[param_id]

        self.base.load_state_dict({**state_dict, "state": base_states})
        self.state = wrapper_states
        self.train_mode = False

    @torch.no_grad()
    def train(self):
        if not self.train_mode:
            for param, state in self.state.items():
                param.copy_(state["y"])
            self.train_mode = True

    @torch.no_grad()
    def eval(self):
        if self.train_mode:
            for param, state in self.state.items():
                param.copy_(state["x"])
            self.train_mode = False

    @torch.no_grad()
    def step(self, closure=None):
        if not self.train_mode:
            raise RuntimeError("Call optimizer.train() before the training forward pass.")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        active_groups = [
            (group, [param for param in group["params"] if param.grad is not None])
            for group in self.param_groups
        ]
        try:
            for group, params in active_groups:
                decay = group.get("weight_decay_at_y", self.weight_decay_at_y)
                decay_step = float(group["lr"]) * decay
                for param in params:
                    if param not in self.state:
                        original = param.detach()
                        self.state[param] = {
                            name: original.clone() for name in ("x", "y", "z")
                        }
                    state = self.state[param]
                    param.copy_(state["z"])
                    if decay_step:
                        param.sub_(state["y"], alpha=decay_step)

            self.base.step()
        except Exception:
            for _, params in active_groups:
                for param in params:
                    state = self.state.get(param)
                    if state is not None:
                        param.copy_(state["y"])
            raise

        for group, params in active_groups:
            k = group.get("k", 0)
            lr = float(group["lr"]) * group.get("d", 1.0)
            lr_max = group["lr_max"] = max(lr, group.get("lr_max", 0.0))
            weight = (k + 1) ** self.r * lr_max**self.weight_lr_power
            weight_sum = group["weight_sum"] = group.get("weight_sum", 0.0) + weight
            ckp1 = weight / weight_sum if weight_sum else 0.0

            for param in params:
                state = self.state[param]
                z, x, y = state["z"], state["x"], state["y"]
                z.copy_(param)
                x.lerp_(z, ckp1)
                y.copy_(x).lerp_(z, 1.0 - self.momentum)
                param.copy_(y)

            group["k"] = k + 1

        return loss
