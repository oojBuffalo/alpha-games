"""The shared §12 hardware requirement for official GPU measurements."""

CANONICAL_GPU_SUBSTRING = "4060 Ti"
# The 8 GB variant reports exactly the same name. Allow for reserved memory.
CANONICAL_MIN_VRAM_GIB = 15.0


def is_canonical_hardware(gpu_name: str, total_memory_bytes: int) -> bool:
    """Accept only the documented RTX 4060 Ti 16 GB, including for stored evidence."""
    return (
        isinstance(gpu_name, str)
        and CANONICAL_GPU_SUBSTRING in gpu_name
        and isinstance(total_memory_bytes, int)
        and total_memory_bytes >= CANONICAL_MIN_VRAM_GIB * 2**30
    )
