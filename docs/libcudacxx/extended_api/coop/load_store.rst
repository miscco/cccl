.. _libcudacxx-extended-api-coop-load-store:

Cooperative load and store
==========================

A group of :math:`P` threads processes a tile of :math:`P N` consecutive items.
Each thread owns a local array of :math:`N` items. ``coop::load`` assigns to that
array and ``coop::store`` writes it back. Neither operation synchronizes threads.

.. warning::

  This is a development draft in the internal ``cuda::__coop`` namespace.
  Define ``_CCCL_ENABLE_GROUPS`` before including any CCCL header.

.. code:: cuda

  #define _CCCL_ENABLE_GROUPS 1
  #include <cuda/__coop/group>
  #include <cuda/__coop/load.h>
  #include <cuda/__coop/store.h>

  namespace coop = cuda::__coop;

  template <class Group>
  __device__ void copy_full_tile(const Group& group, const int* input, int* output)
  {
    int items[4];
    coop::load(group, input, items);
    coop::store(group, output, items);
  }

The array extent determines the number of items per thread. The default
arrangement is ``coop::blocked``. To select another arrangement, pass it after
the required source and destination arguments, for example ``coop::load(group, input, items, coop::striped)``.
Bounds, fill and alignment arguments follow the arrangement when it is supplied,
or the local array when the arrangement is omitted.

Full and partial tiles
----------------------

Use ``coop::full_tile`` when every position is accessible. This omits all bounds
checks. Omitting the bounds argument has the same meaning. Alignment is a
separate decision.

Use ``coop::partial_tile(n)`` to access only the first ``n`` items of the **whole
tile**. The count is relative to the supplied pointer or iterator. Nonpositive
counts access nothing. Counts at least as large as the tile permit every
position. A count must be wrapped in ``coop::partial_tile``, which tells it
apart from a fill value.

.. code:: cuda

  int items[4];
  const auto mapping = coop::make_tile_mapping<4>(group, coop::striped_vectors<2>);
  coop::load(mapping, input, items, coop::partial_tile(remaining), 0);
  coop::store(mapping, output, items, coop::partial_tile(remaining));

A value after the bounds of ``load`` fills invalid local items. It must be
assignable to an item. Without a fill value those items keep their previous
values. Initialize them before using them.
A partial store skips invalid positions. Neither operation accesses a position
behind the bounds.

Decide once per tile
--------------------

``mapping.is_full(remaining)`` tests whether ``remaining >= mapping.size()``.
Use it in a loop that handles full tiles followed by a single tail, or to share
a decision across several operations on the same tile. ``coop::full_tile`` and
``coop::partial_tile(remaining)`` have different types, so a function template
that takes the bounds, like ``scale_tile`` below, is instantiated once for each.
A full tile ignores the fill value.

.. code:: cuda

  // Scales the items of a full or of a partial tile.
  template <class Mapping, class Bounds>
  __device__ void scale_tile(const Mapping& mapping, const float* input, float* output, Bounds bounds)
  {
    float items[Mapping::items_per_thread];
    coop::load(mapping, input, items, bounds, 0.0f);
    for (auto& item : items)
    {
      item *= 2.0f;
    }
    coop::store(mapping, output, items, bounds);
  }

  template <class Group>
  __device__ void scale(const Group& group, const float* input, float* output, int remaining)
  {
    const auto mapping = coop::make_tile_mapping<4>(group);
    if (mapping.is_full(remaining))
    {
      scale_tile(mapping, input, output, coop::full_tile);
    }
    else
    {
      scale_tile(mapping, input, output, coop::partial_tile(remaining));
    }
  }

When the loop already guarantees a full tile, pass ``coop::full_tile`` directly.
Handling both cases instantiates both paths and can increase code size.

Item ownership
--------------

``make_tile_mapping<N>(group, arrangement)`` captures the calling thread's rank
and the group's thread count for arrays of ``N`` items. The arrangement defaults
to ``coop::blocked``. Reuse the mapping across ranges, element types and
operations with the same arrangement and array extent.

For a single operation, pass the group directly to ``load`` or ``store``, as in
the first example. These forms deduce ``N`` from the local array.

For thread rank :math:`r` and local index :math:`i`, ``mapping.index(i)`` gives
the zero-based position in the tile.

- ``coop::blocked`` assigns :math:`r N + i`.
- ``coop::striped`` assigns :math:`i P + r`.
- ``coop::striped_vectors<V>`` assigns :math:`(\lfloor i / V \rfloor P + r)V + (i \bmod V)`.
  The positive vector length :math:`V` must divide :math:`N`.

``mapping.size()`` gives the number of items across all threads. The compile-time
constants ``mapping.items_per_thread`` and ``mapping.vector_size`` give the array
extent and the length of a contiguous run in items.
``mapping.valid_count(bounds)`` gives the length of the valid prefix of **this
thread's array**. It accepts either bounds tag. With ``full_tile`` the result is
the constant ``N``.

The source of a load and the destination of a store are pointers or other
iterators that support subscripting. For an iterator of type ``I``, subscripting
a const iterator with its difference type must yield ``cuda::std::iter_reference_t<I>``.
The item at a position of the tile is ``input[position]`` or ``output[position]``.
All participating threads must agree on the tile, bounds and arrangement.
The ranges must be valid for the selected positions. Synchronize before
another thread consumes stored values or overwrites data still being read.

Alignment and access width
--------------------------

Tiles use the widest eligible access supported by the arrangement, element
type, address and compilation target. A partial tile uses it for the contiguous
runs that lie completely within its first ``n`` items and accesses the items of
the other runs one by one. By default the operation tests alignment at runtime.
All tiles of a range are aligned like its first tile, so the test has the same
outcome for every tile and every thread.

.. code:: cuda

  // Sums the items of the calling thread over all tiles of a range.
  template <class Group>
  __device__ float sum_range(const Group& group, const float* input, unsigned remaining)
  {
    const auto mapping = coop::make_tile_mapping<4>(group);
    float items[4];
    float sum = 0.0f;
    while (mapping.is_full(remaining))
    {
      coop::load(mapping, input, items);
      for (auto item : items)
      {
        sum += item;
      }
      input += mapping.size();
      remaining -= mapping.size();
    }
    if (remaining != 0)
    {
      coop::load(mapping, input, items, coop::partial_tile(remaining), 0.0f);
      for (auto item : items)
      {
        sum += item;
      }
    }
    return sum; // This thread's contribution.
  }

Supply an alignment flag as the last argument to state the alignment instead of
testing it. The operation then contains neither the test nor vector accesses of
other widths.

- ``coop::element_aligned`` selects item-by-item access.
- ``coop::vector_aligned`` promises alignment to the widest eligible access.
  Its width depends on the compilation target and reaches 32 bytes on sm_100
  and newer. To promise a fixed number of bytes, use ``coop::overaligned<A>``.
- ``coop::overaligned<A>`` promises alignment to at least ``A`` bytes, where
  ``A`` is a power of two.

A flag pays off when the alignment is known where the code is written, for
example for a buffer that the caller allocates with that alignment. Otherwise
keep the default, which also uses narrower vectors when the tile is aligned to
less than the widest access.

``coop::is_vector_aligned(mapping, ptr)`` tests the widest eligible alignment
and is false when vectorization is unavailable. Its result holds for all tiles
of the range that starts at ``ptr``, including a partial last one. Check input
and output alignment independently. Use it to choose between two code paths
that state their alignment with a flag, such as two loops over a range. For a
single operation, a branch between ``coop::vector_aligned`` and
``coop::element_aligned`` only repeats the default test, without its narrower
vectors.

Vector accesses apply to contiguous runs of non-volatile, trivially copyable
items that a pointer or another contiguous iterator refers to. Their width
divides the run size in bytes and exceeds the element alignment. Widths range
from 4 to 16 bytes, with 32 bytes available on sm_100 and newer when compiling
with PTX ISA 9.0 or later.
Built-in conversions use element assignment after vector loads or before vector
stores. User-defined conversions and iterators that are not contiguous use
element accesses.
