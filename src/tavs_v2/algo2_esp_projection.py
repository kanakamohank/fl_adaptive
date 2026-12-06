import math
import hashlib
import torch
from typing import Dict

class EphemeralStructuredProjection:
    def __init__(
        self,
        target_k: int,
        model_blocks: Dict[str, int],  
        master_key: bytes = b'default_paper_key',
        k_min_per_block: int = 16,
        projection_type: str = "dense_gaussian",
        sketch_chunk: int = 1 << 20,
    ):
        self.model_blocks = model_blocks  
        self.master_key = master_key      
        self.M = len(model_blocks)        

        # Every block gets at least k_min_per_block dimensions.
        #
        # The detector's statistic is dist^2 / sigma^2, which under a null of
        # honest clients behaves as chi^2(k_m)/k_m: its dispersion is set
        # ENTIRELY by k_m, with sd = sqrt(2/k_m). At k_m = 1 that is a single
        # squared Gaussian -- sd 1.41, and it exceeds five times its own mean
        # 2.5% of the time by chance alone. Since a client is flagged when ANY
        # block fires, ten blocks at k_m = 1 give a false-positive rate near
        # 1 - (1 - 0.025)^10 ~ 22% with no adversary present.
        #
        # The previous allocation was proportional to block size with a floor of
        # 1, which gave k_m = 1 to six of ten blocks on the evaluated model. No
        # choice of tau_z fixes that: the problem is the number of measurements,
        # not where the line is drawn on them. At k_m = 16, sd falls to 0.35 and
        # the per-block false-positive rate becomes negligible.
        # Which projection family generates R_m.
        #
        #   "dense_gaussian" (default)  the historical path: materialise a
        #       k_m x d_m Gaussian table and matmul. Every result on disk was
        #       produced by it, so it stays the default -- switching families
        #       changes the numbers BVD sees, and a silent switch would make
        #       old and new runs incomparable.
        #   "count_sketch"              matrix-free sparse JL. Same k_m, same
        #       E||y||^2, O(chunk) memory instead of O(k_m * d_m).
        #
        # "structured" is accepted and mapped to "dense_gaussian". It is what
        # TavsEspConfig.projection_type has always held, but the strategy
        # never passed it here, so it has never selected anything. Treating
        # it as count_sketch would retroactively change what every existing
        # config means; opting in must be explicit.
        # None means "not set" and takes the default. An empty string does
        # NOT: that is a config that tried to say something and failed, and
        # quietly running the dense path under it would hide the mistake.
        pt = "dense_gaussian" if projection_type is None else str(projection_type)
        if pt == "structured":
            pt = "dense_gaussian"
        if pt not in ("dense_gaussian", "count_sketch"):
            raise ValueError(
                f"projection_type must be 'dense_gaussian' or 'count_sketch' "
                f"(or legacy 'structured', which means dense_gaussian); "
                f"got {projection_type!r}")
        self.projection_type = pt
        # Coordinates whose hash is drawn at a time. Caps peak extra memory
        # at O(sketch_chunk) regardless of block size. Must be >= 1 or the
        # chunk loop would make no progress.
        if int(sketch_chunk) < 1:
            raise ValueError(f"sketch_chunk must be >= 1; got {sketch_chunk}")
        self.sketch_chunk = int(sketch_chunk)
        self.k_min_per_block = max(1, k_min_per_block)
        self.target_k = max(target_k, self.M * self.k_min_per_block)
        self.k_m_allocations = self._allocate_k_m()
        
        # ---> CACHING FIX: Store matrices to prevent 234 GB RAM explosion <---
        self._cached_matrices = {}
        self._cached_round = -1

    def _allocate_k_m(self) -> Dict[str, int]:
        total_d = sum(self.model_blocks.values())
        # Floor first, then distribute what remains in proportion to block size.
        allocations = {block_name: self.k_min_per_block for block_name in self.model_blocks}

        leftover_k = self.target_k - self.M * self.k_min_per_block
        remaining_leftover = leftover_k

        # The leftover lands on the LARGEST block rather than the last one.
        # Previously it went to whichever block happened to be declared last,
        # so on the evaluated model a 10-parameter bias block received four
        # dimensions while a 5120-parameter weight block received one --
        # declaration order, not size, decided the resolution each block was
        # examined at.
        largest = max(self.model_blocks, key=self.model_blocks.get)
        for block_name, d_m in self.model_blocks.items():
            if block_name == largest:
                continue
            extra_k = int(leftover_k * (d_m / total_d))
            allocations[block_name] += extra_k
            remaining_leftover -= extra_k
        allocations[largest] += remaining_leftover

        return allocations

    def _get_secondary_seed(self, block_name: str, round_num: int) -> int:
        seed_data = f"{self.master_key.decode()}_{round_num}_{block_name}".encode()
        return int(hashlib.sha256(seed_data).hexdigest()[:8], 16)

    def _get_or_create_r_m(self, block_name: str, round_num: int, device: torch.device) -> torch.Tensor:
        """Generates the massive JL matrix ONCE per round and caches it."""
        if self._cached_round != round_num:
            # New round! Clear the old matrices from RAM
            self._cached_matrices.clear()
            self._cached_round = round_num
            
        if block_name not in self._cached_matrices:
            d_m = self.model_blocks[block_name]
            k_m = self.k_m_allocations[block_name]
            
            seed = self._get_secondary_seed(block_name, round_num)
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            
            std_dev = 1.0 / math.sqrt(k_m)
            # Generate the matrix just one time
            r_m = torch.normal(mean=0.0, std=std_dev, size=(k_m, d_m), generator=gen, device=device)
            self._cached_matrices[block_name] = r_m
            
        return self._cached_matrices[block_name]

    def _project_block_count_sketch(self, block_name: str, x: torch.Tensor,
                                    round_num: int) -> torch.Tensor:
        r"""Project one block WITHOUT ever materialising R_m.

        Count-Sketch (sparse Johnson-Lindenstrauss). Each of the d_m input
        coordinates is hashed to exactly one of k_m output buckets and given
        a random sign; the projection is one pass of signed accumulation:

            y[h(j)] += s(j) * x[j]        h(j) ~ U{0..k_m-1},  s(j) ~ +-1

        It is UNBIASED for the squared norm with no scale factor, which is
        what BVD's dist^2 statistic consumes. For j != j' the cross term
        s(j) s(j') is +-1 with equal probability, so it vanishes in
        expectation and

            E||y||^2 = sum_b sum_{j: h(j)=b} x_j^2 = ||x||^2

        matching the dense path, where std = 1/sqrt(k_m) gives the same.

        WHY THIS EXISTS
        The dense path stores a k_m x d_m float table. Summed over blocks
        that is k_bar x the whole model, at ANY scale: measured 70.0 MiB for
        cifar_cnn and 0.67 GiB for resnet18 at k_m=16, and 7.56 GiB for
        resnet18 at target_k=2048. A 7B-parameter model would need ~450 GiB.
        The class is named for a STRUCTURED projection but the dense
        Gaussian is the one kind that cannot be applied matrix-free, so the
        O(k) scaling claim did not hold for the projection step.

        WHY IT IS CHUNKED
        Drawing h and s for all d_m coordinates at once would allocate
        d_m int64 + d_m float32 = 12 bytes per parameter -- cheaper than
        dense but still proportional to the model. Generating them in fixed
        slices keeps peak extra memory at O(chunk), independent of d_m, so
        the matrix-free claim is real and not just smaller.

        NOT CACHED, deliberately. Caching the hash would reintroduce the
        d_m-sized tensors this exists to avoid. The seed is derived exactly
        as the dense path derives its own, so the projection is identical
        for every client in a round (required -- clients must be compared
        under the SAME R) and fresh every round (ESP's ephemerality, which
        is what defeats a null-space attack on a static projection).
        """
        d_m = self.model_blocks[block_name]
        k_m = self.k_m_allocations[block_name]
        flat = x.reshape(-1)
        if flat.numel() != d_m:
            raise ValueError(
                f"block {block_name!r} has {flat.numel()} elements but the "
                f"model structure declares {d_m}; a projection under a wrong "
                f"size silently corrupts every distance BVD computes")

        # TWO generators, not one.
        #
        # Interleaving bucket and sign draws on a single stream makes the
        # hash depend on the CHUNK SIZE: with one chunk the stream is
        # (all buckets, all signs), with two it is (buckets_1, signs_1,
        # buckets_2, signs_2), and coordinate 0 gets a different bucket in
        # each. A memory knob would then silently change the projection, so
        # two servers configured differently could not compare clients. The
        # first version of this method had that bug; the chunking test
        # caught it. Separate streams make each quantity one continuous
        # sequence, which chunk boundaries cannot reorder.
        base = self._get_secondary_seed(block_name, round_num)
        g_bucket = torch.Generator(device=flat.device)
        g_bucket.manual_seed(base)
        g_sign = torch.Generator(device=flat.device)
        g_sign.manual_seed(base ^ 0x5DEECE66)
        out = torch.zeros(k_m, dtype=flat.dtype, device=flat.device)
        step = min(self.sketch_chunk, d_m)
        for start in range(0, d_m, step):
            n = min(step, d_m - start)
            buckets = torch.randint(0, k_m, (n,), generator=g_bucket,
                                    device=flat.device, dtype=torch.long)
            # randint over {0,1} -> {-1,+1}.
            signs = torch.randint(0, 2, (n,), generator=g_sign,
                                  device=flat.device,
                                  dtype=flat.dtype).mul_(2.0).sub_(1.0)
            out.index_add_(0, buckets, signs * flat[start:start + n])
        return out

    def generate_and_project_block(self, block_name: str, g_i_m: torch.Tensor, round_num: int) -> torch.Tensor:
        if self.projection_type == "count_sketch":
            return self._project_block_count_sketch(block_name, g_i_m, round_num)
        # Fetch the cached matrix instead of building it from scratch
        r_m = self._get_or_create_r_m(block_name, round_num, g_i_m.device)
        return torch.matmul(r_m, g_i_m.view(-1))

    def project_client_update(self, client_update: Dict[str, torch.Tensor], round_num: int) -> Dict[str, torch.Tensor]:
        projected_update = {}
        for block_name, g_i_m in client_update.items():
            if block_name in self.model_blocks:
                projected_update[block_name] = self.generate_and_project_block(block_name, g_i_m, round_num)
        return projected_update