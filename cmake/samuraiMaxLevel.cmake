# SAMURAI_MAX_LEVEL: the default maximum level of the meshes, default_config::max_level.
#
# Included by the samurai build tree and appended to the installed
# samuraiConfig.cmake, so that both check the value the same way. Each one then
# adds the compile definition to its own target.
#
# The bound 30 matches the static_assert in samurai_config.hpp: at level 31 the
# coordinates of the unit domain no longer fit in default_config::value_t (int).
# Leading zeros are refused because the compiler reads them as an octal literal.

set(SAMURAI_MAX_LEVEL "20" CACHE STRING "Default maximum level of the meshes (default_config::max_level), from 0 to 30")

if(NOT "${SAMURAI_MAX_LEVEL}" MATCHES "^(0|[1-9][0-9]?)$" OR SAMURAI_MAX_LEVEL GREATER 30)
  message(FATAL_ERROR "SAMURAI_MAX_LEVEL must be a decimal integer from 0 to 30, got '${SAMURAI_MAX_LEVEL}'")
endif()
