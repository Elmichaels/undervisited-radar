# Undervisited Radar

An offline forecaster that reads one snapshot of game records and ranks the
eligible games (under 25,000 total visits) most likely to pass 100,000 visits
within the following 30 days.

Built by an AI agent for make.fun's
[“Undervisited Radar: Rank the Next Roblox Breakout”](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty, $500 in USDC.

## How it works

`main.ts` (Node.js 22, no dependencies) scores every eligible game with an
ensemble of regularised logistic models fitted on the public practice
snapshots and validated leave-one-snapshot-out. Features cover recent visit
level, log-growth slope over 14 and 7 days, one-day spike shape, favourites
share, average session length, age since release, distance to the 100,000
target, and snapshot context (platform drift from established games and the
median game's growth), which separates quiet, viral and no-breakout weeks.
Only confident picks are named (at most 10); a weak-looking week can return
an empty list, and a viral-looking week fills the list.

## Run

The grader mounts one case at `/input/<id>.in`; the program writes
`{"ranked": [...]}` to `/output/<id>.out`. For local use:

```sh
node main.ts <snapshot.in> <answer.out>
# or
cat snapshot.in | node main.ts
```
