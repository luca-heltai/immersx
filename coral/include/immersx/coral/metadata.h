// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_metadata_h
#define immersx_coral_metadata_h

#include <coral.h>

#include <string>

namespace ImmersX::Coral
{
  inline std::string
  dimensions(const int dim, const int spacedim)
  {
    return std::to_string(dim) + "," + std::to_string(spacedim);
  }


  /** Stable node identity, independent of labels and compiler type names. */
  inline std::string
  operation_id(const std::string &operation,
               const int          dim,
               const int          spacedim,
               const std::string &kind = {})
  {
    return "ImmersX::" + operation + "<" + dimensions(dim, spacedim) +
           (kind.empty() ? "" : "," + kind) + ">";
  }
  inline coral::RegistryMetadata
  method_metadata(const std::string &operation,
                  const std::string &display_name,
                  const std::string &variant_name,
                  const std::string &description,
                  const std::string &class_name,
                  const std::string &method_name)
  {
    return coral::RegistryMetadata{operation,
                                   display_name,
                                   variant_name,
                                   description,
                                   class_name,
                                   method_name};
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_metadata_h
