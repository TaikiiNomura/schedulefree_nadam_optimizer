# schedulefree_nadam_optimizer

```py
optimizer = ScheduleFreeWrapper(
                base=torch.optim.NAdam(
                    model.parameters(), # set models params
                    lr=lr,
                    betas=betas,
                    decoupled_weight_decay=True, # you need decoupled
                ),
                momentum=beta_sf,
            ),
```
