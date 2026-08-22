# Unity Client (Integration Scripts Only)

This folder holds the **client-side integration scripts** that drive the card-game demo frontend shown in the README/`docs/manual.md`. The full Unity project is **not** redistributed here.

## Why only the scripts?

The Unity project depends on third-party asset packs (UI kits, card art) whose licenses do not permit redistribution, so a clone would be a sea of `Missing (Script)` references rather than a runnable game. The client is also a demo frontend only — it adds no insight into the surrogate model itself. What *is* worth reading — how the client talks to the model server — is captured in these two files.

## Files

- **`Server_Manager.cs`** — HTTP client to the model server. Encodes the hand `B` and field `A` as JSON, `POST`s to `/predict`, parses `{ "success": true, "predicted_move": [[b0,a0],[b1,a1],[b2,a2]] }`. No bundled executable; the server is started from this repo (`python -m AI_algorithm.server`, port 5000).
- **`AI_turn.cs`** — Maps the returned `predicted_move` onto on-screen card objects and performs the insertions. `predicted_move[i] = [OrderOfB, OrderOfA]`: `OrderOfB` selects which hand card plays at step `i`; `OrderOfA` selects the insertion slot among the non-empty ponds.

## Communication protocol

```
POST http://127.0.0.1:5000/predict
Content-Type: application/json

Request:  { "A": [2,7,8,9,1,12], "B": [11,8,3] }   // field (6 cards), hand (3 cards)
Response: { "success": true, "predicted_move": [[0,4],[2,6],[1,8]] }
```

Card values: `J=11, Q=12, K=13`. `A` holds 6 distinct values; `B` holds 3 (repeats allowed).

Any HTTP client that speaks this protocol can drive the server — Unity is not required. See `docs/manual.md` → *Running the Server* and *Game Demo Demonstration*.
