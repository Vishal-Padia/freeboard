# freeboard

In asynchronous reinforcement learning, the policy can change while a model is still generating a response. By the time the trainer uses that response, it may be learning from decisions an older policy made.

Freeboard studies how this lag affects training in mixture-of-experts models. We compare IPO and IcePop and test whether reusing the original expert choices during training helps. The goal is to find which approach improves accuracy most per GPU-dollar and which signals warn of instability.
