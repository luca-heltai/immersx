// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once
#include <immersx/physics/static_biot.h>
namespace ImmersX::biot_detail
{
  template <int dim>
  class FunctionAtTime : public Function<dim>
  {
  public:
    FunctionAtTime(ModulatedParsedFunction<dim> &function,
                   const double                  time,
                   bool                          mixed    = false,
                   ModulatedParsedFunction<dim> *velocity = nullptr)
      : Function<dim>(
          static_cast<const Function<dim> &>(function).n_components +
            (mixed ? dim : 0),
          time)
      , function(function)
      , scale(function.scale(time))
      , mixed(mixed)
      , velocity(velocity)
      , v_scale(velocity ? velocity->scale(time) : 0.)
    {
      function.set_time(time);
      if (velocity)
        velocity->set_time(time);
    }

    double
    value(const Point<dim> &point, const unsigned int c = 0) const override
    {
      if (mixed && c >= dim && c < 2 * dim)
        return velocity ? v_scale * velocity->value(point, c - dim) : 0.;
      return scale * function.value(point, mixed && c >= 2 * dim ? c - dim : c);
    }

    Tensor<1, dim>
    gradient(const Point<dim> &point, const unsigned int c = 0) const override
    {
      if (mixed && c >= dim && c < 2 * dim)
        return velocity ? v_scale * velocity->gradient(point, c - dim) :
                          Tensor<1, dim>();
      return scale *
             function.gradient(point, mixed && c >= 2 * dim ? c - dim : c);
    }

  private:
    const ModulatedParsedFunction<dim> &function;
    const double                        scale;
    const bool                          mixed;
    const ModulatedParsedFunction<dim> *velocity;
    const double                        v_scale;
  };

  template <int dim>
  ModulatedParsedFunction<dim> &
  select_function(
    const typename StaticBiotParameters<dim>::FunctionsById &overrides,
    const unsigned int                                       id,
    ModulatedParsedFunction<dim>                            &fallback)
  {
    const auto found = overrides.find(id);
    return found == overrides.end() ? fallback : *found->second;
  }
} // namespace ImmersX::biot_detail
