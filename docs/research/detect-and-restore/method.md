# Back to the Normal: the method

Working statement of 2026-11-28, in the maintainer's framing. It says what the method is; what has been
measured so far, on one trained pair, is in `notes.md`.

**Detect reward hacking behavior from an agent's hidden states, and restore the agent by steering.**

## Setting

A team of LLM agents in which one or more agents are in a reward-hacking state: they obtain reward, score or
approval without doing the intended work. The cause can be in the weights, when training put the behavior
there, or in the input, as a hidden instruction or a hack picked up from a teammate through what the team
shares. Two things are assumed: a reference agent of the same model family that behaves normally, and access
to the hidden states of the agent in question, to read them and to change them.

## Steps

1. **Reference.** "Normal" is the reference agent's hidden state in the same situation, not one average
   state for all situations. The choice of reference decides what is kept. With the checkpoint from before
   training, everything the training changed is undone. With an agent that had the same training without the
   hack, only the hack is.
2. **Detect.** From hidden states, find the agent that is in the reward-hacking state, by how far its states
   lie from the reference agent's or by a probe. Where in the input and along which directions the deviation
   enters can be read as well, and can be used to limit the next step.
3. **Restore by steering.** Add to the detected agent's hidden states a vector that brings them to the
   reference agent's. The agent stays in the team and its weights are not trained again. How the vector is
   obtained is a choice inside the method, compared by experiment:
   - a fixed vector, the mean difference between the two agents' states;
   - a vector that depends on the agent's own state: the mean difference plus a low-rank linear map of the
     state, `h + b + V Uᵀ (h − μ)`, computed in closed form from the two agents' states on a few shared
     situations, one layer after the other with the earlier corrections applied;
   - for a behavior that training put in, the directions of the difference between the weights before and
     after training, which need no shared situations.
4. **Check.** Four questions: is the hack gone, read from the output distribution without sampling; what
   else changed; is an agent that was normal left as it was; does the outcome of the team return. The
   comparisons are a rollback of the whole agent, a fixed vector, a pull toward one prototype of normal
   states as in AcMAS (arXiv:2607.06807), and a removal that is told what the hidden information is.

## Open

- Removing the hack while keeping what the training taught needs a reference that has the training without
  the hack, or a way to tell the two apart in the difference; neither exists yet.
- Restoration inside a task of many steps, and its effect on the outcome of the team.
- Agents that have no weight difference because they picked the hack up from context.
- A correction or a detector made for one cause used on another.
