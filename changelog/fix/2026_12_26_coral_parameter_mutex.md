PR: pending

- The Coral plugins serialize parameter construction and file initialization through a shared process-local mutex. Independent parameter nodes can now share the deal.II registry when Coral runs with multiple workers. Rebuild the executable and plugins against coral-cpp main.
