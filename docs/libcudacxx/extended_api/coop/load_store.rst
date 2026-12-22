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
Bounds, fill and transfer options follow the arrangement when it is supplied,
or the local array when the arrangement is omitted.

Full and partial tiles
----------------------

Use ``coop::full_tile`` to select the entire tile, or omit the bounds argument.
For ordinary iterators this omits all bounds checks. A shifted origin still
excludes earlier positions.

Use ``coop::partial_tile(n)`` to access only the first ``n`` items of the **whole
tile**. The count is relative to tile position zero. Nonpositive
counts access nothing. Counts at least as large as the tile permit every
position. A count must be wrapped in ``coop::partial_tile``, which tells it
apart from a fill value.

Use ``coop::partial_tile(first, last)`` for the half-open interval
``[first, last)`` of tile positions. Endpoints are clamped to the tile.
An empty or reversed interval accesses nothing.

.. code:: cuda

  int items[4];
  const auto mapping = coop::make_tile_mapping<4>(group, coop::striped_vectors<2>);
  coop::load(mapping, input, items, coop::partial_tile(remaining), 0);
  coop::store(mapping, output, items, coop::partial_tile(remaining));

A value after the bounds of ``load`` fills invalid local items. It must be
assignable to an item. Without a fill value those items keep their previous
values. Initialize them before using them.
A partial store skips invalid positions.

Decide once per tile
--------------------

``mapping.is_full(remaining)`` tests whether ``remaining >= mapping.size()``.
Use it in a loop that handles full tiles followed by a single tail, or to share
a decision across several operations on the same tile. ``coop::full_tile`` and
``coop::partial_tile(remaining)`` have different types, so a function template
that takes the bounds, like ``scale_tile`` below, is instantiated once for each.
With an ordinary iterator a full tile ignores the fill value.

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

``mapping.slice<K>(first)`` gives the mapping of the ``K`` consecutive local items
from local index ``first`` on, as the only items of the thread: a ``load`` or
``store`` through it transfers these items alone. ``K`` must divide the vector
length and ``first`` must be a multiple of ``K``.

Use the mapping to find the valid items in the calling thread's array.
These queries use the same bounds as ``load`` and ``store``.

- ``mapping.is_valid(i, bounds)`` tests local item ``i``.
- ``mapping.first_valid(bounds)`` gives the first valid local index, or ``N`` if none is valid.
- ``mapping.valid_count(bounds)`` counts the valid local items. For ``full_tile`` it returns ``N``.
- ``mapping.valid_mask(bounds)`` gives the valid local items as one bit per local item, for at most 32 items per
  thread.

The source of a load and the destination of a store are pointers or other
iterators that support subscripting. For an iterator of type ``I``, subscripting
a const iterator with its difference type must yield ``cuda::std::iter_reference_t<I>``.
The item at a position of the tile is ``input[position]`` or ``output[position]``.
All participating threads must agree on the tile, bounds and arrangement.
The ranges must be valid for the selected positions. Synchronize before
another thread consumes stored values or overwrites data still being read.

Shifted origins
---------------

Use ``coop::tile_origin(first, position)`` when ``first`` points at a position
inside the tile. Earlier positions are invalid even with ``full_tile``.
A valid position ``i`` accesses ``first[i - position]``. This avoids forming
a pointer before the allocation.

.. code:: cuda

  coop::load(mapping, coop::tile_origin(input, head), items,
             coop::partial_tile(head, last), 0);

The origin is an unsigned tile position. An origin past the tile makes the
transfer empty. The caller must provide storage for the selected positions.
The mapping sees only the explicit bounds, so include ``head`` in the bounds
when querying validity as in the example above.

Alignment flags and guarantees describe ``first``.
``coop::is_vector_aligned(mapping, coop::tile_origin(first, position))``
checks the translated vector addresses. For example, if ``input`` is vector
aligned, ``tile_origin(input + 1, 1)`` preserves that alignment even when
``input + 1`` is only element aligned. In that case, keep the default
alignment test. Pass ``coop::vector_aligned`` only when ``first`` itself
meets the alignment requirement.

Alignment and access width
--------------------------

Tiles use the widest eligible access supported by the arrangement, element
type, address and compilation target. A partial tile uses vector accesses
only for runs that lie entirely within its bounds. It accesses the remaining
items individually. By default the operation tests alignment at runtime.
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
testing it. For ordinary iterators this removes the test and the fallback to
narrower vectors.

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

For representation copies, the assignment selected for the actual source
and destination must be trivial. This preserves the effects of user-defined
assignments, including those that modify a mutable source. CUDA extended
floating-point vector types retain their representation-copy path.

Transfer environments
---------------------

The last argument of every overload is an environment. It uses the same
``cuda::std::execution::env`` composition and query protocol as CUB, so an
algorithm can pass on the environment it was called with. Properties that a
transfer does not know are ignored, and absent transfer properties use their
defaults. Bounds, fill values and arrangements remain explicit arguments.

.. code:: cuda

  #include <cuda/execution>
  #include <cuda/std/execution>

  auto input_env = cuda::std::execution::env{
    cuda::execution::guarantee(coop::alignment<16>),
    coop::access_width<16>,
    coop::load_cache::evict_first};

  coop::load(mapping, input, items, coop::partial_tile(remaining), 0, input_env);

  // Output alignment is independent of input alignment.
  auto output_env = cuda::std::execution::env{coop::access_width<8>};
  coop::store(mapping, output, items, coop::partial_tile(remaining), output_env);

The properties are exported by both load and store headers, and are also
available from ``<cuda/__coop/transfer_env.h>``:

- ``coop::alignment<A>`` promises that the supplied memory operand is aligned
  to at least ``A`` bytes. Pass it inside ``cuda::execution::guarantee``.
  The alignment is a fact about the operand at this call, after all offsets.
  It does not impose an access width. Wider accesses are still tested at
  runtime.
- ``coop::access_width<W>`` limits cooperative vectorization to ``W`` bytes,
  independently of alignment. ``W`` is a positive power of two.
  ``access_width<1>`` selects item-by-item access. This controls combining items
  into vectors; it does not split a single large item into one-byte accesses.
  The default permits the widest eligible access for the current target.
- ``coop::load_cache::evict_first`` prefers global loads that evict their L1
  cache lines first. With PTX ISA 8.3 or later on sm_70 and newer, eligible
  representation loads use ``ld.global.L1::evict_first`` at the selected width.
  Shared and local memory, volatile accesses and user-defined conversions
  retain their ordinary behavior. Noncontiguous iterators retain their
  subscripting operations.
  Unsupported targets use ordinary loads. ``coop::load_cache::normal`` is the
  default. Stores ignore this load-only preference.
  A single item is loaded this way only when it is arithmetic, at most 8 bytes
  wide and read through a pointer. Other single items use ordinary loads.

The alignment flags are environments built from these properties.
``coop::element_aligned`` is ``coop::access_width<1>``. ``coop::overaligned<A>``
guarantees ``coop::alignment<A>`` and limits the accesses to
``coop::access_width<A>``. ``coop::vector_aligned`` is ``coop::overaligned``
to the widest access. A flag composes with other properties, for example
``cuda::std::execution::env{coop::access_width<8>, coop::overaligned<16>}``.

The settings are compile-time tags. A transfer reads them from the types that
the environment answers its queries with, and evaluates no query. A custom
environment answers ``coop::get_access_width_t`` and
``coop::get_load_cache_t`` with the corresponding property types, and
``coop::get_alignment_t`` in its guarantees. An argument is an environment if
it advertises ``property_keys``, as the environments of
``cuda::std::execution`` do, or answers the guarantees, access width or load
cache query. A value that is no environment is a fill value. Loads and stores
do not validate the advertised queries of an environment.

Composition uses the first provider that answers a query. An earlier local
property can override a later default. Two guarantees bundles do not
merge: the first bundle answers the guarantees query, and
``coop::overaligned<A>`` is such a bundle. Combine guarantees within one bundle.

Each operand has its own environment. A global input, a separate flags array,
a shared stage and each output segment may have different properties. Keep
bounds and fill specific to each transfer as well.

Propagating alignment through offsets
-------------------------------------

``coop::offset_alignment<ByteOffset>(env)`` returns the transfer settings of
``env`` for an operand at a byte offset: the guaranteed alignment becomes
``gcd(A, ByteOffset)``, where zero preserves ``A``, and the access width and
cache preference are kept. Advance the iterator separately. For a shifted
origin, use the byte offset of the iterator supplied to ``tile_origin``.

.. code:: cuda

  auto segment_env = coop::offset_alignment<4 * sizeof(int)>(input_env);
  coop::load(mapping, input + 4, items, bounds, segment_env);

For a dynamic element offset, ``sizeof(T)`` is a safe choice. More generally
use any known positive divisor of the byte offset.

The result holds only these settings. It keeps no reference to ``env``
and answers no other query, so compose it with ``env`` where an algorithm
needs the other properties as well. It is an empty object, so a host algorithm
can pass ``coop::offset_alignment<0>(env)`` to its kernel in place of an
environment that holds a stream or a memory resource.
