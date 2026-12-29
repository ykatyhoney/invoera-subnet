"""The reference architectures a miner's pack holds weights for, and the reader of a pack (invoera.arch.pack).

Nothing a miner sends is run: a pack is tensors for one of the listed architectures (invoera.arch.gbt, cwm-gbt/1, and
invoera.arch.seq, cwm-seq/1; invoera.arch.listed checks the contract's list against this code), read by this
package's own parser with the contract's limits, inside the runner's box. The rows each architecture reads, and the
request a runner gets, are invoera.arch.features.
"""
