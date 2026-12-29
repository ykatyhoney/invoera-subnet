# The panel's answers: format cwm-panel/1

The bar a miner is paid above is the best skill of the public baseline panel (`invoera.baselines`) on the same
cases. The panel answers every case of a set once, when the set is made. Its answers are stored with the set, and
validators score those stored files with the same scorer they use for miners. A validator never runs a panel
member, so it needs neither LightGBM nor the panel's random draws to find the same bar.

This page is the format of those stored files, its one reader (`invoera.panelfmt`), the command that writes them
(`invoera.panelset`) and the test vectors a second implementation is checked against.

## Layout

A panel folder holds one folder per case, named by its case id, and nothing else:

```
<case>/index.json         the case's index
<case>/<member>.json      one answer file per panel member
```

In a set, the panel folder is `score/panel/`. A set has one exactly when its manifest is of the second form: every
line carries `panel_sha256` (see `invoera.cases`). The command writes the same layout into its output folder, and
adds `done.json` at the top.

Each member file holds exactly the bytes `invoera.answers.answer_bytes` wrote: compact JSON in ASCII, with no
newline. It is read only through `invoera.answers.parse_answer_file`.

## Members

`cwm-panel/1` means exactly these twelve members, in this order. Any change to the list is a new format.

| Track | Members |
|---|---|
| T1 | `C`, `B1`, `B2`, `B3` |
| T2 | `T2-share`, `T2-choice` |
| T3 | `T3-snaive`, `T3-ets`, `T3-gbt`, `T3-stock` |
| T4 | `T4-clim`, `T4-sim` |

A case's members are those of every track it has a query on, in this order. A case with queries on every track has
12; a case with only `no_stockout` queries has 4. The LightGBM members (`B3`, `T3-gbt`) are always included,
because a smaller panel is a different bar.

## The index

The index is one JSON object in canonical bytes, the same canonical form as the week record:
- sorted keys;
- no spaces;
- ASCII;
- no float anywhere;
- exactly one final newline.

It is at most 4,096 bytes, and it must equal the canonical bytes of what it decodes to. That one rule refuses
whitespace, key order, escapes, repeated keys, `-0`, `1.0`, `1e0`, leading zeros and a byte-order mark.

| Key | Value |
|---|---|
| `format` | `"cwm-panel/1"` |
| `case` | the case id; equal to the manifest line's `case` |
| `case_sha256` | 64 lowercase hex; equal to the manifest line's `case_sha256` |
| `week` | 0 to 2^31 − 1: the week the set is scored in |
| `subnet_tree` | 40 lowercase hex: the tree of the subnet code that ran the panel. The reader compares it with the tree the set's record pins, never with its own tree, so a later release still reads an older set |
| `members` | `[[member, sha256, size], ...]`: exactly the case's members, in order. `sha256` is 64 lowercase hex; `size` is from 1 to the case's `answer_cap` |
| `env` | what the members ran under (below) |

A manifest line's `panel_sha256` is the sha-256 of its case's index bytes. The index holds the sha-256 and size of
every member file. So that one hash pins every byte of the case's panel, and the manifest's own sha-256 (which the
week record carries) pins every case's panel.

### env

| Key | Value |
|---|---|
| `lock` | the sha-256 of the panel's lock file, `requirements/panel.lock` |
| `packages` | `[[name, version], ...]`: the lock's pins, sorted by name. At most 24 pairs; a name is at most 32 characters, a version at most 24 |
| `python` | 3.11 to 3.13, as `X.Y.Z` |
| `machine` | `x86_64` or `aarch64` |
| `cpu` | 16 hex digits: a hash of the processor model, never its name |
| `libc` | `glibc-X.Y` or `musl-X.Y` (a third number allowed) |
| `threads` | the number of threads the members ran with, 1 to 256 (the command uses 1) |

Every case of a set must carry the same `env`.

`env` is a record, not a proof: whoever runs the panel writes it. It is needed to run the members again and get
the same bytes (a rebuild), but it is not enough for that. A validator's score from the stored files needs no `env`
at all: what the files mean is fixed by their hashes.

With the widest `env` and twelve members, an index is still under 4,096 bytes. The tests check this.

## done.json

`done.json` (format `cwm-panel-done/1`) is the command's last write. It uses the same canonical bytes as the
index:

```
{"env": {...}, "files": [[path, sha256, size], ...], "format": "cwm-panel-done/1", "subnet_tree": "...", "week": W}
```

`files` lists every file of its folder but itself, sorted by path.

`done.json` is a check between the user that made the panel and the user that takes it. It is not part of what is
scored. A set holds no `done.json`, and its manifest pins its panel instead. When a set's panel was copied from the
command's folder, the copy is checked against the maker's own `done.json` in the maker's folder, never against a
copy of it.

**Its cap** grows with the set: 4,096 bytes for the head, plus 128 bytes for each file it lists. One listed file is
at most 113 bytes:
- 1 for the opening bracket;
- 2 + 33 for the longest path, `c_<16 hex>/T3-snaive.json`;
- 1 + 66 for the sha-256;
- 1 + 7 for a size of at most 2 MiB (`answer_max_bytes`);
- 1 for the closing bracket;
- 1 for the comma.

For a set of N cases that all ask every track, the files number 13 per case (an index and 12 members). With
N = 10,000, a number chosen for the example, `done.json` may hold at most 4,096 + 128 × 130,000 = 16,644,096
bytes, while the largest it can really be is 130,000 × 113 bytes plus the head, under 15.0 MB. The cap follows the
set's own count, so a set of any size fits and nothing larger does.

**The whole folder's cap** is the sum of every file's own cap: 4,096 per index, plus `answer_cap(case)` per member
file, plus `done.json`'s cap when it is there.

## The reader

`invoera.panelfmt.read_panel(folder, cases, *, week, tree, done=None, owner=None, done_owner=None)` returns a whole
`Panel`, or raises `PanelError` with one code. It never returns part of a panel.

**Its arguments:**
- `cases` gives, per case, the manifest's `case_sha256` and `panel_sha256`, its members and its answer cap
  (`panel_case(record, case_sha256, panel_sha256)`).
- `week` and `tree` are the set's.
- `done` is one of:
  - `None`, for a set's panel folder;
  - `"here"`, for the command's own folder, where `owner` is then required;
  - the path of the maker's folder, whose `done.json` the files are checked against; `done_owner` is then
    required.

**How it reads:**
- It imports nothing outside the standard library and the subnet's own pure modules, so a program that holds a
  week's truth can run it under `python -I -S`.
- Every path component is opened relative to a held folder descriptor, with `O_NOFOLLOW`. No link is followed at
  any level, the panel folder's own path included.
- Only plain files and folders are accepted.
- Every size is checked from `fstat` before a byte is read. At most that size plus one byte is read, and a file
  that grew or shrank meanwhile is refused.

**The codes, in the order they are checked:**

| Code | Refused |
|---|---|
| `panel-entry` | a link, a FIFO, a device, a folder where a file belongs or the reverse, or a name off the layout |
| `panel-owner` | an entry not owned by the uid the caller names |
| `panel-extra` | a case folder for a case not in the set, a file that is not one of the case's members, or more entries in a folder than its layout allows |
| `panel-missing` | a case without its folder, its index or one of its member files |
| `panel-total` | the sizes of all files over the folder's cap |
| `done` | `done.json` missing, over its cap, not canonical, of another week or tree, or not listing exactly the files present with their sizes and sha-256 |
| `index-size` | an index over 4,096 bytes |
| `index-bytes` | not ASCII, not one JSON object, a float, or not its own canonical bytes |
| `index-keys` | a key other than the seven, or one missing |
| `index-format` | `format` other than `cwm-panel/1` |
| `index-case` | `case` or `case_sha256` not the manifest's |
| `index-week` | `week` not the set's |
| `index-tree` | `subnet_tree` not the set's pinned tree |
| `index-members` | members not exactly the case's, in order, or a malformed sha-256 or size |
| `index-env` | `env` off its rules, or different from another case's or from `done.json`'s |
| `panel-hash` | the index's sha-256 not the manifest's `panel_sha256` |
| `answer-size` | a member file's size not its index size |
| `answer-hash` | a member file's sha-256 not its index sha-256 |
| `answer-void` | a member answer that `parse_answer_file` voids |

**The same fault, whatever the listing order.** With several faults, the reader raises the same one whatever
order the folder lists its entries in:
1. First the folder as a whole: each of the first six codes over every entry, before the next code.
2. Then the cases, in case-id order. Within a case, its index comes first, then its members in panel order.
3. A folder holding more entries than its layout allows is refused as `panel-extra` at once, before any entry is
   looked at.

**`answer-void`** is checked by `Panel.check_answers` (and `CaseSet.read_panel`) and by `Panel.parsed`. A void
panel answer is the subnet's own fault, never a miner's, and the set is refused. It is never treated as a missing
member.

**Using a Panel.** `Panel.member_bytes` and `Panel.parsed` read a member file again on every call. They check it
against the index by the same rules, so a file changed after it was read is refused when it is used.
`Panel.parsed` reads with the case's record, which must have the manifest's `case_sha256`.

**A set's panel:**
- `CaseSet.read_panel(week=…, tree=…)` reads it whole. It checks each index against its manifest line, then parses
  every member answer once and drops it.
- `invoera.scorecheck.bars_from_panel(cases, panel)` gives each track's bar from those stored files only. Each
  member is judged on its own track only. There is no option to leave a member out.

## The command

```
python -I -B -X pycache_prefix=<a fresh empty folder> -c "import sys; sys.path.insert(0, '<absolute checkout path>'); import runpy; runpy.run_module('invoera.panelset', run_name='__main__')" \
    make --cases <folder of case files> --out <new folder> --week W --tree <40 hex>
```

**What it does:**
- It reads only the case files in `--cases`. The folder must hold only plain files named `c_<16 hex>.json`; links
  and any other entry refuse the run. It is never given a truth.
- Each member answers each case with the case's panel seed, taking the cases in case-id order. Under the same `env`,
  a run gives the same bytes every time.
- Every answer is read back by `parse_answer_file` before it is written. An answer the reader would void stops the
  command.
- It writes `done.json` last, to a temporary name, synced, then renamed.

**Run again:**
- With a `done.json` that checks, it writes nothing.
- An output folder without `done.json` is removed and made again only if it is this command's own unfinished work:
  nothing in it but case-id folders holding `index.json` or `<member>.json` files, and `.done.json.tmp`, every entry
  a plain file or folder owned by the command's user, found without following a link. Anything else is refused, and
  nothing is removed. The removal goes through folder descriptors held from the check on, the folder itself through
  its parent's. A folder that changes while it is checked is refused with nothing removed; one that changes while it
  is removed stops the run.
- Files are written 0640 and folders 0750, whatever the umask.
- A `done.json` that does not check is refused, and nothing is removed.

**It refuses to start unless:**
- Python runs isolated (`-I`), writes no bytecode (`-B`), and uses a bytecode prefix outside the checkout;
- the code it imported lies under the checkout;
- the checkout's tree hash is `--tree`. The command computes it in Python, as git computes it, over every file in
  the checkout. No git command or `.git` folder is used, so a stray file, a `__pycache__` folder or a `.git` folder
  changes it;
- every package pinned in `requirements/panel.lock` is installed at its pinned version;
- LightGBM imports.

These checks catch an honest mistake only. By the time they run, Python's start-up and its site-packages have
already run. The barrier against a changed environment is how the checkout and its environment are installed and
started, which this command cannot check.

Exit status: 0 done, 2 refused (one line on stderr says why).

## What this format does not close

- **A compromised panel maker.** Whoever runs the panel writes its answers and its `env`. A compromised maker can
  set any bar with answers that parse, or swap two members' files consistently. Only a rebuild catches that: running
  the members again on the same machine type and `env`, by another user, and comparing hashes.
- **Publication.** Panel files are answers to private cases. They are never published; only their hashes leave,
  through the manifest's sha-256.

## The week record

The week record of format 1 has a field `sets[].panel_answers_sha256`, which assumed one panel file per set. For a
set in this format, nothing writes or reads that field. The panel is pinned through the manifest (`panel_sha256` on
each line, and `manifest_sha256` in the record).

## Test vectors

`tests/vectors/cwm-panel/` is written by `tools/make_panel_vectors.py`, from the committed toy cases and toy answers
and made-up values only. A test regenerates the folder and requires the same bytes.

**What it holds:**
- `vectors.json`: the week, the tree, the `env`, each case's id, `case_sha256`, `panel_sha256`, members and
  `answer_cap`, and the two caps.
- `good/`: a folder the command made, with `done.json`, for the two toy cases. Every member of a case holds that
  case's toy answer.
- `ok/<name>/expected.json` and `bad/<name>/expected.json`, each with these keys:
  - `verdict`: `"ok"` or `"refused"`;
  - `code`;
  - `reader`: `"pool"` for any implementation of the reader, `"subnet"` where the answers are parsed;
  - `mode`: `"results"` means the folder is read as the command's own (`done` here, the owner being the test's own
    uid); `"set"` means `done.json` is removed first and each case's `panel_sha256` comes from `vectors.json`, or
    from the vector's own `panel_sha256`;
  - and how to build the folder from `good/`:
    - `remove`: paths to delete;
    - `write`: path → a file in the vector's folder;
    - `make`: entries git cannot hold, made at test time: a `link`, a `fifo`, a `folder` in place of a file, or a
      file truncated to a `size`;
    - `owner: "other"`: pass a uid other than the test's own; never `chown`.

Every code has at least one vector. Further vectors cover:
- the canonical edge cases;
- an index at its cap and one byte past it;
- a member name that differs only in case;
- two faults in two cases (the first case's fault is raised);
- each rule of `done.json` (keys, week, tree, order, a path twice, a size, an index's sha-256);
- a folder over its entry count whose extra entry would also break the entry rule (the count is decided first);
- a member file shorter than its index says (refused by its size, not its hash).

A second implementation must give the same code, not only the same verdict, on every vector marked `pool`.
