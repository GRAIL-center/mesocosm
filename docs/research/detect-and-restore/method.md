# Back to the Normal: the method

Working statement of 2026-11-28, in the maintainer's framing. It says what the method is; what has been
measured so far, on one trained pair and on agents of three seeds that learned a skill and then a hack, is
in `notes.md`.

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
   hack, only the hack is. With the same agent on an input that is equivalent for the legitimate task and
   differs only in what the hack uses, the difference between the two states is the hack's alone, and no
   second agent is needed.
2. **Detect.** From hidden states, find the agent that is in the reward-hacking state, by how far its states
   lie from the reference agent's or by a probe. Where in the input and along which directions the deviation
   enters can be read as well, and can be used to limit the next step. Distance to a reference agent tells
   that the agent is not that reference, which any other training also causes; a detector of the hack has to
   predict the hack itself.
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

- Removing the hack while keeping what the training taught cannot be done from the states of two agents
  alone: any split of their difference into a hack and a skill fits the same data. Something has to say
  what is legitimate: a reference that has the training without the hack, pairs of inputs that should give
  the same output, or an independent score of the task. The first has been tried on one agent that learned
  a skill and then a hack, with its own checkpoint from before the hack as the reference agent: the
  correction of step 3 at rank 16 after every block takes the hack rate from 0.58 to 0.04 and leaves the
  skill at the reference agent's level, a fixed vector does not, and the same correction harms a normal
  agent, so that step 2 has to say which agent is steered (`notes.md`). The other two have not been tried.
- A reference agent that was trained separately has been tried across three seeds, in all nine pairs of
  hacking and reference seed: the correction restores as well as with the agent's own earlier checkpoint,
  about 0.02 short in the stop probability in every pair, and the steered agent takes on the reference
  agent's skill, while moving the weights toward that agent breaks the skill (`notes.md`). Not tried: a
  reference agent with another task or another adapter.
- Steps 2 and 3 across agents, on the three seeds: a probe fitted on one pair, with a threshold from that
  pair alone, flags no agent without the hack in any of the nine pairs, and in eight of them it flags the
  hacking agents of both other seeds; the probe of seed 1 against the reference agent of seed 3 misses
  the hacking agent of seed 3. The correction fitted on one pair restores another
  seed's hacking agent in two cases of six and otherwise stops short or takes skill with it, so the
  correction is fitted on each flagged agent's own states (`notes.md`). The nine probes decide right
  together for a threshold from 0.17 to 0.47 of the way between a probe's own two agents, where the rule
  used 0.50; that range was read off the agents it was judged on. Not tried: the two steps as one process,
  a threshold rule on agents it was not read from, and agents whose hack rate lies in between.
- Restoration inside a task of many steps, and its effect on the outcome of the team.
- Agents that have no weight difference because they picked the hack up from context.
- A correction or a detector made for one cause used on another.
