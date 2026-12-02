// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II
// library.
//
// ---------------------------------------------------------------------

#ifndef immersx_matrix_operator_h
#define immersx_matrix_operator_h

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/observer_pointer.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/sparsity_pattern.h>

#include <functional>
#include <map>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace ImmersX
{
  /** Erase a backend-specific LinearOperator payload at an execution boundary.
   */
  template <typename Range, typename Domain, typename Payload>
  dealii::LinearOperator<Range, Domain>
  payload_free(const dealii::LinearOperator<Range, Domain, Payload> &op)
  {
    // The input may be a temporary. Retain one operator so copies of the
    // payload-free callbacks share its state instead of copying it six times.
    const auto source =
      std::make_shared<const dealii::LinearOperator<Range, Domain, Payload>>(
        op);
    dealii::LinearOperator<Range, Domain> result;
    result.is_null_operator = source->is_null_operator;
    result.vmult            = [source](Range &dst, const Domain &src) {
      source->vmult(dst, src);
    };
    result.vmult_add = [source](Range &dst, const Domain &src) {
      source->vmult_add(dst, src);
    };
    result.Tvmult = [source](Domain &dst, const Range &src) {
      source->Tvmult(dst, src);
    };
    result.Tvmult_add = [source](Domain &dst, const Range &src) {
      source->Tvmult_add(dst, src);
    };
    result.reinit_range_vector = [source](Range &dst, const bool omit) {
      source->reinit_range_vector(dst, omit);
    };
    result.reinit_domain_vector = [source](Domain &dst, const bool omit) {
      source->reinit_domain_vector(dst, omit);
    };
    return result;
  }

  /**
   * A linear operator together with optional matrix provenance.
   *
   * The operator view is deliberately payload-free so it can be combined with
   * operators from other backends.  The materializer is the only supported way
   * to recover matrix data: callers must never try to infer a matrix from a
   * generic LinearOperator.
   */
  template <typename VectorType, typename MatrixType>
  struct MaterializedOperator
  {
    using Matrix          = MatrixType;
    using Operator        = dealii::LinearOperator<VectorType, VectorType>;
    using MatrixObserver  = dealii::ObserverPointer<const MatrixType>;
    using Materialize     = std::function<std::shared_ptr<MatrixType>()>;
    using MaterializeInto = std::function<void(MatrixType &)>;

    struct DirectMatrixTerm
    {
      MatrixObserver source;
      double         factor = 1.;
    };

    Operator        view;
    Materialize     materialize;
    MaterializeInto materialize_into;
    MatrixObserver  observed_matrix;
    bool            observes_matrix = false;
    bool            direct_matrix   = false;

    /** The view and materialized values stay fixed for this operator's
     * lifetime. Shared materializations must not be modified by consumers.
     * Execution snapshots may retain this operator without copying it.
     * Native matrices that can change during evaluation must leave this false.
     */
    bool                          immutable = false;
    std::vector<DirectMatrixTerm> direct_matrix_terms;

    bool
    is_materializable() const
    {
      return static_cast<bool>(materialize);
    }

    std::shared_ptr<MatrixType>
    matrix() const
    {
      AssertThrow(is_materializable(),
                  dealii::ExcMessage(
                    "This operator has no matrix provenance."));
      return materialize();
    }

    /** Materialize directly into the caller's concrete destination. */
    void
    materialize_into_matrix(MatrixType &destination) const
    {
      AssertThrow(static_cast<bool>(materialize_into),
                  dealii::ExcMessage(
                    "This operator cannot materialize into a destination."));
      materialize_into(destination);
    }

    /** Return the observed source for a leaf matrix-backed operator. */
    const MatrixType *
    source_matrix() const
    {
      return direct_matrix ? observed_matrix.get() : nullptr;
    }

    /** Clear provenance when a transformation changes matrix entries. */
    void
    clear_direct_matrix_source()
    {
      observed_matrix = nullptr;
      observes_matrix = false;
      direct_matrix   = false;
      direct_matrix_terms.clear();
    }
  };

  namespace detail
  {
    template <typename MatrixType, typename = void>
    struct has_in_place_transpose : std::false_type
    {};

    template <typename MatrixType>
    struct has_in_place_transpose<
      MatrixType,
      std::void_t<decltype(std::declval<MatrixType &>().transpose())>>
      : std::true_type
    {};

    template <typename MatrixType, typename = void>
    struct has_distributed_partitions : std::false_type
    {};

    template <typename MatrixType>
    struct has_distributed_partitions<
      MatrixType,
      std::void_t<
        decltype(std::declval<const MatrixType &>()
                   .locally_owned_domain_indices()),
        decltype(std::declval<const MatrixType &>()
                   .locally_owned_range_indices()),
        decltype(std::declval<const MatrixType &>().get_mpi_communicator())>>
      : std::true_type
    {};

    template <typename MatrixType, typename = void>
    struct has_sparse_reinit : std::false_type
    {};

    template <typename MatrixType>
    struct has_sparse_reinit<
      MatrixType,
      std::void_t<decltype(std::declval<MatrixType &>().begin(
                    std::declval<typename MatrixType::size_type>())),
                  decltype(std::declval<MatrixType &>().reinit(
                    std::declval<const dealii::SparsityPattern &>()))>>
      : std::true_type
    {};

    template <typename MatrixType, typename = void>
    struct has_reinit_and_copy_from : std::false_type
    {};

    template <typename MatrixType>
    struct has_reinit_and_copy_from<
      MatrixType,
      std::void_t<decltype(std::declval<MatrixType &>().reinit(
                    std::declval<const MatrixType &>())),
                  decltype(std::declval<MatrixType &>().copy_from(
                    std::declval<const MatrixType &>()))>> : std::true_type
    {};

    template <typename MatrixType, typename = void>
    struct has_reinit_dimensions : std::false_type
    {};

    template <typename MatrixType>
    struct has_reinit_dimensions<
      MatrixType,
      std::void_t<decltype(std::declval<MatrixType &>().reinit(
        std::declval<typename MatrixType::size_type>(),
        std::declval<typename MatrixType::size_type>()))>> : std::true_type
    {};

    template <typename MatrixType>
    std::shared_ptr<dealii::SparsityPattern>
    make_sparsity(const MatrixType &source)
    {
      dealii::DynamicSparsityPattern dynamic_sparsity(source.m(), source.n());
      for (typename MatrixType::size_type i = 0; i < source.m(); ++i)
        for (auto entry = source.begin(i); entry != source.end(i); ++entry)
          dynamic_sparsity.add(i, entry->column());

      auto sparsity = std::make_shared<dealii::SparsityPattern>();
      sparsity->copy_from(dynamic_sparsity);
      return sparsity;
    }

    template <typename MatrixType>
    void
    set_matrix_values(MatrixType &destination, const MatrixType &source)
    {
      for (typename MatrixType::size_type i = 0; i < source.m(); ++i)
        for (auto entry = source.begin(i); entry != source.end(i); ++entry)
          destination.set(i, entry->column(), entry->value());
    }

    template <typename MatrixType>
    std::shared_ptr<MatrixType>
    make_matrix_with_sparsity(
      const std::shared_ptr<dealii::SparsityPattern> &sparsity)
    {
      auto result = std::shared_ptr<MatrixType>(
        new MatrixType(), [sparsity](MatrixType *pointer) { delete pointer; });
      result->reinit(*sparsity);
      return result;
    }

    template <typename MatrixType>
    void
    copy_matrix(MatrixType &destination, const MatrixType &source)
    {
      if constexpr (has_sparse_reinit<MatrixType>::value)
        {
          destination.reinit(source);
          destination.copy_from(source);
        }
      else if constexpr (has_reinit_dimensions<MatrixType>::value)
        {
          destination.reinit(source.m(), source.n());
          destination.copy_from(source);
        }
      else if constexpr (has_reinit_and_copy_from<MatrixType>::value)
        {
          destination.reinit(source);
          destination.copy_from(source);
        }
      else
        {
          static_assert(has_reinit_dimensions<MatrixType>::value,
                        "MatrixType has no supported direct copy operation.");
        }
    }

    /** Clone a matrix using its backend-native copy operation. */
    template <typename MatrixType>
    std::shared_ptr<MatrixType>
    clone_matrix(const MatrixType &matrix)
    {
      if constexpr (has_distributed_partitions<MatrixType>::value &&
                    has_reinit_and_copy_from<MatrixType>::value)
        {
          auto result = std::make_shared<MatrixType>();
          copy_matrix(*result, matrix);
          return result;
        }
      else if constexpr (has_distributed_partitions<MatrixType>::value)
        {
          const auto row_partition    = matrix.locally_owned_range_indices();
          const auto column_partition = matrix.locally_owned_domain_indices();
          const auto communicator     = matrix.get_mpi_communicator();
          dealii::DynamicSparsityPattern sparsity(matrix.m(),
                                                  matrix.n(),
                                                  row_partition);
          for (const auto row : row_partition)
            if (matrix.row_length(row) != 0)
              for (auto entry = matrix.begin(row), end = matrix.end(row);
                   entry != end;
                   ++entry)
                sparsity.add(row, entry->column());

          auto result = std::make_shared<MatrixType>();
          result->reinit(
            row_partition, column_partition, sparsity, communicator, false);
          for (const auto row : row_partition)
            if (matrix.row_length(row) != 0)
              for (auto entry = matrix.begin(row), end = matrix.end(row);
                   entry != end;
                   ++entry)
                result->set(row, entry->column(), entry->value());
          result->compress(dealii::VectorOperation::insert);
          return result;
        }
      else if constexpr (has_sparse_reinit<MatrixType>::value)
        {
          auto sparsity = make_sparsity(matrix);
          auto result   = make_matrix_with_sparsity<MatrixType>(sparsity);
          set_matrix_values(*result, matrix);
          return result;
        }
      else
        {
          auto result = std::make_shared<MatrixType>();
          copy_matrix(*result, matrix);
          return result;
        }
    }

    template <typename MatrixType>
    std::shared_ptr<MatrixType>
    transpose_matrix(std::shared_ptr<MatrixType> matrix)
    {
      if constexpr (has_distributed_partitions<MatrixType>::value)
        {
          using size_type = typename MatrixType::size_type;
          using Entry     = std::pair<std::pair<size_type, size_type>, double>;

          // Trilinos' transpose() toggles the apply flag but preserves the
          // matrix shape.  Materialization instead needs a true matrix with
          // exchanged row and column spaces.  Route each source entry to the
          // rank owning its new row before constructing the target sparsity
          // pattern, so rectangular distributed transposes retain remote
          // entries as well as local ones.
          const auto row_partition = matrix->locally_owned_domain_indices();
          const auto col_partition = matrix->locally_owned_range_indices();
          const auto communicator  = matrix->get_mpi_communicator();

          dealii::IndexSet columns(matrix->n());
          for (const auto row : col_partition)
            if (matrix->row_length(row) != 0)
              for (auto entry = matrix->begin(row), end = matrix->end(row);
                   entry != end;
                   ++entry)
                columns.add_index(entry->column());
          columns.compress();

          const auto owners =
            dealii::Utilities::MPI::compute_index_owner(row_partition,
                                                        columns,
                                                        communicator);
          std::map<size_type, unsigned int> owner_by_column;
          auto                              column = columns.begin();
          for (unsigned int i = 0; i < owners.size(); ++i, ++column)
            owner_by_column.emplace(*column, owners[i]);

          std::map<unsigned int, std::vector<Entry>> to_send;
          for (const auto row : col_partition)
            if (matrix->row_length(row) != 0)
              for (auto entry = matrix->begin(row), end = matrix->end(row);
                   entry != end;
                   ++entry)
                to_send[owner_by_column.at(entry->column())].push_back(
                  {{entry->column(), row}, entry->value()});

          const auto received =
            dealii::Utilities::MPI::some_to_some(communicator, to_send);
          dealii::DynamicSparsityPattern sparsity(matrix->n(),
                                                  matrix->m(),
                                                  row_partition);
          std::vector<Entry>             local_entries;
          for (const auto &[rank, entries] : received)
            {
              (void)rank;
              for (const auto &entry : entries)
                {
                  sparsity.add(entry.first.first, entry.first.second);
                  local_entries.push_back(entry);
                }
            }

          auto result = std::make_unique<MatrixType>();
          result->reinit(
            row_partition, col_partition, sparsity, communicator, false);
          for (const auto &entry : local_entries)
            result->set(entry.first.first, entry.first.second, entry.second);
          result->compress(dealii::VectorOperation::insert);
          return result;
        }
      else if constexpr (has_sparse_reinit<MatrixType>::value)
        {
          dealii::DynamicSparsityPattern dynamic_sparsity(matrix->n(),
                                                          matrix->m());
          for (typename MatrixType::size_type i = 0; i < matrix->m(); ++i)
            for (auto entry = matrix->begin(i), end = matrix->end(i);
                 entry != end;
                 ++entry)
              dynamic_sparsity.add(entry->column(), i);

          auto sparsity = std::make_shared<dealii::SparsityPattern>();
          sparsity->copy_from(dynamic_sparsity);
          auto result = make_matrix_with_sparsity<MatrixType>(sparsity);
          for (typename MatrixType::size_type i = 0; i < matrix->m(); ++i)
            for (auto entry = matrix->begin(i), end = matrix->end(i);
                 entry != end;
                 ++entry)
              result->set(entry->column(), i, entry->value());
          return result;
        }
      else
        {
          auto result = std::make_shared<MatrixType>(matrix->n(), matrix->m());
          for (typename MatrixType::size_type i = 0; i < matrix->m(); ++i)
            for (typename MatrixType::size_type j = 0; j < matrix->n(); ++j)
              (*result)(j, i) = (*matrix)(i, j);
          return result;
        }
    }

    template <typename MatrixOperatorRange>
    auto
    sum_matrices(const MatrixOperatorRange &operators)
    {
      using MatrixOperator = typename MatrixOperatorRange::value_type;
      using MatrixType     = typename MatrixOperator::Matrix;

      auto first = operators.front().matrix();
      if constexpr (has_distributed_partitions<MatrixType>::value)
        {
          const auto row_partition    = first->locally_owned_range_indices();
          const auto column_partition = first->locally_owned_domain_indices();
          const auto communicator     = first->get_mpi_communicator();
          dealii::DynamicSparsityPattern sparsity(first->m(),
                                                  first->n(),
                                                  row_partition);
          const auto                     add_graph = [&](const auto &matrix) {
            // Trilinos end(row) scans forward to the next nonempty row.
            for (const auto row : row_partition)
              if (matrix.row_length(row) != 0)
                for (auto entry = matrix.begin(row), end = matrix.end(row);
                     entry != end;
                     ++entry)
                  sparsity.add(row, entry->column());
          };
          add_graph(*first);
          first.reset();
          for (std::size_t i = 1; i < operators.size(); ++i)
            add_graph(*operators[i].matrix());
          auto result = std::make_shared<MatrixType>();
          result->reinit(
            row_partition, column_partition, sparsity, communicator, false);
          // Recipes are replayable. Keep one temporary contribution at a time
          // rather than retaining every materialized term until the sum ends.
          for (const auto &op : operators)
            {
              const auto matrix = op.matrix();
              for (const auto row : row_partition)
                if (matrix->row_length(row) != 0)
                  for (auto entry = matrix->begin(row), end = matrix->end(row);
                       entry != end;
                       ++entry)
                    result->add(row, entry->column(), entry->value());
            }
          result->compress(dealii::VectorOperation::add);
          return result;
        }
      else if constexpr (has_sparse_reinit<MatrixType>::value)
        {
          dealii::DynamicSparsityPattern graph(first->m(), first->n());
          const auto                     add_graph = [&](const auto &matrix) {
            for (typename MatrixType::size_type row = 0; row < matrix.m();
                 ++row)
              for (auto entry = matrix.begin(row), end = matrix.end(row);
                   entry != end;
                   ++entry)
                graph.add(row, entry->column());
          };
          add_graph(*first);
          first.reset();
          for (std::size_t i = 1; i < operators.size(); ++i)
            add_graph(*operators[i].matrix());
          auto sparsity = std::make_shared<dealii::SparsityPattern>();
          sparsity->copy_from(graph);
          auto result = make_matrix_with_sparsity<MatrixType>(sparsity);
          for (const auto &op : operators)
            {
              const auto matrix = op.matrix();
              for (typename MatrixType::size_type row = 0; row < matrix->m();
                   ++row)
                for (auto entry = matrix->begin(row), end = matrix->end(row);
                     entry != end;
                     ++entry)
                  result->add(row, entry->column(), entry->value());
            }
          return result;
        }
      else
        {
          auto result = clone_matrix(*first);
          first.reset();
          for (std::size_t i = 1; i < operators.size(); ++i)
            result->add(1., *operators[i].matrix());
          return result;
        }
    }

    template <typename MatrixOperatorRange>
    auto
    collect_direct_matrix_terms(const MatrixOperatorRange &operators)
    {
      using MatrixOperator = typename MatrixOperatorRange::value_type;
      using DirectTerm     = typename MatrixOperator::DirectMatrixTerm;
      std::vector<DirectTerm> terms;
      if (operators.empty())
        return terms;

      for (const auto &op : operators)
        {
          if (!op.immutable || op.direct_matrix_terms.empty())
            return std::vector<DirectTerm>();
          terms.insert(terms.end(),
                       op.direct_matrix_terms.begin(),
                       op.direct_matrix_terms.end());
        }
      return terms;
    }

    template <typename MatrixType, typename DirectTermRange>
    void
    sum_direct_matrix_terms_into(MatrixType            &destination,
                                 const DirectTermRange &terms)
    {
      static_assert(has_distributed_partitions<MatrixType>::value,
                    "Direct source assembly requires a distributed matrix.");
      AssertThrow(!terms.empty(),
                  dealii::ExcMessage("Cannot sum an empty matrix list."));
      const auto *first = terms.front().source.get();
      AssertThrow(first != nullptr,
                  dealii::ExcMessage("A direct matrix source expired."));

      const auto row_partition    = first->locally_owned_range_indices();
      const auto column_partition = first->locally_owned_domain_indices();
      const auto communicator     = first->get_mpi_communicator();
      dealii::DynamicSparsityPattern sparsity(first->m(),
                                              first->n(),
                                              row_partition);
      for (const auto &term : terms)
        {
          const auto *matrix = term.source.get();
          AssertThrow(matrix != nullptr,
                      dealii::ExcMessage("A direct matrix source expired."));
          AssertThrow(matrix->m() == first->m() && matrix->n() == first->n() &&
                        matrix->locally_owned_range_indices() ==
                          row_partition &&
                        matrix->locally_owned_domain_indices() ==
                          column_partition &&
                        matrix->get_mpi_communicator() == communicator,
                      dealii::ExcMessage(
                        "Direct matrix sources have incompatible layouts."));
          for (const auto row : row_partition)
            if (matrix->row_length(row) != 0)
              for (auto entry = matrix->begin(row), end = matrix->end(row);
                   entry != end;
                   ++entry)
                sparsity.add(row, entry->column());
        }

      destination.reinit(
        row_partition, column_partition, sparsity, communicator, false);
      for (const auto &term : terms)
        {
          const auto *matrix = term.source.get();
          for (const auto row : row_partition)
            if (matrix->row_length(row) != 0)
              for (auto entry = matrix->begin(row), end = matrix->end(row);
                   entry != end;
                   ++entry)
                destination.add(row,
                                entry->column(),
                                term.factor * entry->value());
        }
      destination.compress(dealii::VectorOperation::add);
    }

    template <typename DirectTermRange>
    auto
    sum_direct_matrix_terms(const DirectTermRange &terms)
    {
      using MatrixType = std::remove_const_t<
        std::remove_pointer_t<decltype(terms.front().source.get())>>;
      auto result = std::make_shared<MatrixType>();
      sum_direct_matrix_terms_into(*result, terms);
      return result;
    }

    template <typename MatrixOperatorRange>
    auto
    sum_materialized_matrices(const MatrixOperatorRange &operators)
    {
      using MatrixOperator = typename MatrixOperatorRange::value_type;
      using MatrixType     = typename MatrixOperator::Matrix;
      if constexpr (has_distributed_partitions<MatrixType>::value)
        {
          const auto direct_terms = collect_direct_matrix_terms(operators);
          if (!direct_terms.empty())
            return sum_direct_matrix_terms(direct_terms);
        }
      return sum_matrices(operators);
    }
  } // namespace detail

  /** Build a payload-free operator while retaining the source matrix. */
  template <typename VectorType, typename MatrixType>
  MaterializedOperator<VectorType, MatrixType>
  matrix_operator(const MatrixType &matrix)
  {
    static_assert(
      std::is_base_of<dealii::EnableObserverPointer, MatrixType>::value,
      "matrix_operator requires an EnableObserverPointer matrix; pass an "
      "explicit lifetime-owning materializer for non-observable matrices.");

    MaterializedOperator<VectorType, MatrixType> result;
    result.view =
      payload_free(dealii::linear_operator<VectorType, VectorType>(matrix));
    result.observed_matrix = &matrix;
    result.observes_matrix = true;
    result.direct_matrix   = true;
    result.materialize     = [source = result.observed_matrix]() {
      return detail::clone_matrix(*source);
    };
    result.materialize_into = [source =
                                 result.observed_matrix](MatrixType &dst) {
      detail::copy_matrix(dst, *source);
    };
    return result;
  }

  /** Build a payload-free operator whose callbacks own the matrix.
   * Materialization shares that storage; consumers that modify it must clone
   * shared matrices, as the matrix-backed algebra below does.
   */
  template <typename VectorType, typename MatrixType>
  MaterializedOperator<VectorType, MatrixType>
  matrix_operator(std::shared_ptr<MatrixType> matrix)
  {
    AssertThrow(matrix != nullptr,
                dealii::ExcMessage(
                  "An owned matrix operator requires a matrix."));
    MaterializedOperator<VectorType, MatrixType> result;
    const auto                                   view =
      payload_free(dealii::linear_operator<VectorType, VectorType>(*matrix));
    const auto retain = [matrix](const auto &operation) {
      return [matrix, operation](auto &destination, const auto &source) {
        operation(destination, source);
      };
    };
    result.view.reinit_range_vector  = retain(view.reinit_range_vector);
    result.view.reinit_domain_vector = retain(view.reinit_domain_vector);
    result.view.vmult                = retain(view.vmult);
    result.view.vmult_add            = retain(view.vmult_add);
    result.view.Tvmult               = retain(view.Tvmult);
    result.view.Tvmult_add           = retain(view.Tvmult_add);
    result.materialize               = [matrix]() { return matrix; };
    result.materialize_into          = [matrix](MatrixType &destination) {
      detail::copy_matrix(destination, *matrix);
    };
    return result;
  }

  /** Build an operator retaining a const shared matrix owner.
   * Explicit materialization returns a copy; immutable execution snapshots can
   * retain the operator and its sparse entries without copying them.
   */
  template <typename VectorType, typename MatrixType>
  MaterializedOperator<VectorType, MatrixType>
  matrix_operator(std::shared_ptr<const MatrixType> matrix)
  {
    AssertThrow(matrix != nullptr,
                dealii::ExcMessage(
                  "An owned matrix operator requires a matrix."));
    MaterializedOperator<VectorType, MatrixType> result;
    const auto                                   view =
      payload_free(dealii::linear_operator<VectorType, VectorType>(*matrix));
    const auto retain = [matrix](const auto &operation) {
      return [matrix, operation](auto &destination, const auto &source) {
        operation(destination, source);
      };
    };
    result.view.reinit_range_vector  = retain(view.reinit_range_vector);
    result.view.reinit_domain_vector = retain(view.reinit_domain_vector);
    result.view.vmult                = retain(view.vmult);
    result.view.vmult_add            = retain(view.vmult_add);
    result.view.Tvmult               = retain(view.Tvmult);
    result.view.Tvmult_add           = retain(view.Tvmult_add);
    result.materialize = [matrix]() { return detail::clone_matrix(*matrix); };
    result.materialize_into = [matrix](MatrixType &destination) {
      detail::copy_matrix(destination, *matrix);
    };
    result.observed_matrix = matrix.get();
    result.observes_matrix = true;
    result.direct_matrix   = true;
    result.immutable       = true;
    result.direct_matrix_terms.push_back({result.observed_matrix, 1.});
    return result;
  }

  /** Scale a matrix-backed operator without losing its matrix provenance. */
  template <typename VectorType, typename MatrixType>
  MaterializedOperator<VectorType, MatrixType>
  operator*(const double                                        factor,
            const MaterializedOperator<VectorType, MatrixType> &source)
  {
    auto result          = source;
    result.direct_matrix = false;
    for (auto &term : result.direct_matrix_terms)
      term.factor *= factor;
    result.view       = factor * source.view;
    const auto cached = source.immutable ?
                          std::make_shared<std::shared_ptr<MatrixType>>() :
                          nullptr;
    if (source.is_materializable())
      result.materialize = [factor, source, cached]() {
        if (cached && *cached)
          return *cached;
        if (factor == 1.)
          return source.matrix();
        // Aliasing shared_ptr owners can hide a cached matrix's other users.
        // Scale a copy even when the returned pointer has use_count() == 1.
        const auto observed = source.source_matrix();
        auto       matrix   = observed ? detail::clone_matrix(*observed) :
                                         detail::clone_matrix(*source.matrix());
        *matrix *= factor;
        if (cached)
          *cached = matrix;
        return matrix;
      };
    if (cached && result.materialize)
      result.materialize_into =
        [materialize = result.materialize](MatrixType &destination) {
          detail::copy_matrix(destination, *materialize());
        };
    else if (source.materialize_into)
      result.materialize_into = [factor, source](MatrixType &destination) {
        source.materialize_into_matrix(destination);
        destination *= factor;
      };
    return result;
  }

  template <typename VectorType, typename MatrixType>
  MaterializedOperator<VectorType, MatrixType>
  operator*(const MaterializedOperator<VectorType, MatrixType> &source,
            const double                                        factor)
  {
    return factor * source;
  }

  /** Transpose a matrix-backed operator without losing its provenance. */
  template <typename VectorType, typename MatrixType>
  MaterializedOperator<VectorType, MatrixType>
  transpose_operator(const MaterializedOperator<VectorType, MatrixType> &source)
  {
    auto result = source;
    result.clear_direct_matrix_source();
    result.view       = dealii::transpose_operator(source.view);
    const auto cached = source.immutable ?
                          std::make_shared<std::shared_ptr<MatrixType>>() :
                          nullptr;
    if (source.is_materializable())
      result.materialize = [source, cached]() {
        if (cached && *cached)
          return *cached;
        auto matrix = detail::transpose_matrix(source.matrix());
        if (cached)
          *cached = matrix;
        return matrix;
      };
    if (source.materialize_into)
      result.materialize_into =
        [materialize = result.materialize](MatrixType &destination) {
          AssertThrow(static_cast<bool>(materialize),
                      dealii::ExcMessage(
                        "This operator has no matrix provenance."));
          detail::copy_matrix(destination, *materialize());
        };
    return result;
  }
} // namespace ImmersX

#endif // immersx_matrix_operator_h
