# Proposal: Elf-101, a Christmas hamper packing helper

## The user and the problem

Every December, churches, schools and NGOs in Accra pack Christmas hampers for families: a small basket each of treats for a family's children. The work happens on one long table. Volunteers pour donated items out of boxes, and a few people count them into hampers by hand.

**The user is the volunteer coordinator of a hamper drive.** They have a table of donations, a recipe ("each hamper gets 3 sweets, 2 biscuits and 1 toy"), a handful of volunteers who come and go, and a deadline.

Their friction:

- **Counting is the slow part.** Putting an item in a basket is easy; remembering what each basket already has is not.
- **Mistakes are unfair.** A miscounted hamper means one family gets less than another, and nobody notices until the baskets are closed.
- **Nobody knows the total.** "How many full hampers can we make from what's left?" is a guess until everything is packed.

## What Elf-101 does

Volunteers pour items into a tray at one end of the table. Elf-101, an SO-101 arm with the RDK X5 as its only computer:

1. Sees each item in the tray with the stereo camera and identifies it on the BPU.
2. Picks the next item that a hamper still needs and places it in that hamper.
3. Keeps a live count for every hamper on a web page anyone can open on their phone, and says when a hamper is complete.
4. Tells the coordinator what's missing: "Hamper 3 needs 1 toy. 2 of 3 hampers possible with what's in the tray."
5. **Stops the moment a hand enters its workspace**, and carries on when the hand leaves, so volunteers can keep working beside it.

## Why this matters (what's different)

- **The count is the product.** Packing is the arm's job; the guarantee that every hamper matches the recipe is the coordinator's real need. Every placement updates a ledger.
- **Safe beside people without a cage.** A second model on the BPU watches for hands. The arm pauses instead of the volunteers having to stand back. That's what makes it usable at a real packing table.
- **No setup.** No calibration targets to place and no laptop: power it on, open the page, pour items in.
- **Cheap and rebuildable.** An open-source arm, one board and about USD 30 of extra parts. A school or church can build one.
- **Everything runs on the board.** No cloud, which matters where internet at a venue is unreliable.

## How you use it

1. Set the recipe and number of hampers on the web page (defaults are filled in).
2. Place the empty hamper baskets in the marked spots.
3. Pour items into the tray and press **Start**.
4. Watch the counts fill in. Top up the tray whenever it runs low; the arm pauses while your hand is inside.
5. A physical stop button halts everything at any time.

## Measurable goals

Targets set before building. The final README will report the measured numbers against them, including the misses.

| Metric | Target | How it's measured |
|---|---|---|
| Item detection speed on the BPU | ≥ 15 FPS at 640×640 | Logged frame times over a 60 s run |
| Two models at once | Hand guard ≥ 10 FPS while item detection keeps ≥ 15 FPS | Both nodes' frame times logged together |
| Item detection accuracy | ≥ 90% of items correctly found and named in 50 test images | Hand-labelled test set of the real items |
| Pick-and-place success | ≥ 16 of 20 picks (80%) | 20 picks with items poured randomly into the tray |
| Packing throughput | ≥ 3 items per minute | Timed full run of 3 hampers |
| Hamper count accuracy | 100% of finished hampers match the recipe | Each hamper checked by hand after the run |
| Hand pause | Arm stops within 300 ms of a hand entering the workspace | Video frame count plus logs, 10 trials |
| Emergency stop | Arm stops within 200 ms of the button press | Video frame count plus logs |

## Grounding

Before the board arrives, I'm interviewing a coordinator of a real Christmas hamper drive in Accra about how packing works today. Their answers set the recipe, the items and the default number of hampers, and they're quoted in the final write-up.

## Scope

- **In:** 3 item types (wrapped sweets, small biscuit packs, a 3D-printed toy cat), 3 hampers, one tray, the web page, hand pause, stop button.
- **Stretch (only if the core works by Dec 12):** spoken counts through a speaker; a voice request such as "one more sweet in hamper 2".
- **Out:** items too big or heavy for the gripper (drinks, tins, large packs), closing or wrapping hampers. The demo uses small items; a full-size hamper would need a bigger gripper, and the counting and safety logic carry over unchanged.
