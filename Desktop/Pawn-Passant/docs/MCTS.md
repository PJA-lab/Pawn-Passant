# Monte Carlo Tree Search

## Phases

### 1. Selection

Traverse from root using PUCT until reaching an unexpanded or terminal node:

```
score = Q + c_puct × P × sqrt(N_parent) / (1 + N_child)
```

Q is negated at each level to alternate player perspective.

### 2. Expansion

Expand all legal children with policy priors from the neural network.

### 3. Evaluation

Leaf nodes are evaluated by the value head. Terminal nodes use game outcome (+1/-1/0).

### 4. Backup

Propagate value up the tree, negating at each level for alternating turns.

## Visit-Count Policy

After simulations, child visit counts normalize to the move policy:

```
π(a) = N(a) / Σ N(a')
```

## Temperature

- `temperature > 0`: Sample proportional to `visit_count^(1/T)`
- `temperature = 0`: Select highest visit count

## Dirichlet Noise

During self-play only, root child priors are mixed:

```
P' = (1 - ε) × P + ε × Dir(α)
```

Encourages exploration of diverse openings and avoids self-play collapse.

## Proof-of-Concept Limitations

- Single-threaded CPU search
- No transposition table
- No virtual loss for parallelization
- Low default simulation counts (25–100)

These limits are intentional for local development and portfolio demonstration.
