# The pack commitment: cwm-pack-v1

A miner names a pack on chain with one commitment string:

```
cwm-pack-v1:<hf_repo_id>@<revision>:<binding>
```

- `<hf_repo_id>`: the Hugging Face repo, by the same rules as commit-v1 (`commitment.valid_repo`).
- `<revision>`: the repo's 40-hex commit id, which never changes.
- `<binding>`: the first 32 hex digits of sha256(`pack_digest` + the committing hotkey's SS58 address), as text: commit-v1's `secure_hash`, with the pack's digest in place of the adapter's.
- The string is ASCII and at most 128 bytes, so the repo id can be about 40 characters long. Nothing is stripped: a space, a newline or upper-case hex refuses it.

## The pack digest

`pack_digest` is the sha-256 of `weekrecord.canonical`'s bytes of the pack's file list: `[[path, sha256, size], ...]`, sorted by path, with one final newline. It is computed over the plain files, whether or not the pack is uploaded encrypted.

- A path has 1 to 4 parts joined by `/`. Each part is 1 to 64 letters, digits, `.`, `_` or `-`, starting with a letter or digit. A path is at most 200 characters.
- A sha-256 is 64 lowercase hex digits. A size is a whole number from 0 to 2^40.
- A pack has 1 to 256 files, each path once.

## What the binding does

Commitments can be read before they land. Copying another miner's string gains nothing: its binding is checked against the hotkey that committed it, so it fails for the copier. Re-uploading another miner's files under one's own commitment needs their `pack_digest`, which the commitment does not reveal, and the pack is not readable before the commitment is final. After that, an earlier commitment wins over a copy. The binding is 128 bits.

A miner commits first. The pack becomes readable only after the commitment's block is final, and a validator fetches only `publish_grace_blocks` after it.

## Test vectors

`tests/vectors/cwm-pack-v1.json` holds a file list, its canonical text, its digest, the binding for one hotkey and for another, the commitment string, and strings that must be refused, each with the reason. The hotkeys are the public development keys Alice and Bob. `tests/test_pack_commitment.py` checks each value in closed form.
