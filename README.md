# schedulefree_nadam_optimizer

```py
optimizer = ScheduleFreeWrapper(
                base=torch.optim.NAdam(
                    model.parameters(), # set models params
                    lr=0.0025,
                    betas=(0.9, 0.999),
                    decoupled_weight_decay=True, # you need decoupled
                ),
                momentum=0.9,
            ),
```
