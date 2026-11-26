#ifndef KYTY_COMMON_ASSERT_H_
#define KYTY_COMMON_ASSERT_H_

#include "common/common.h"
#include "common/logging/log.h"

#include <stdexcept>
#include <string_view>

namespace Common {

// While a SoftExitScope is enabled on this thread, fatal errors throw SoftExitError instead of
// terminating, so a caller can reject one unit of work (e.g. an unsupported shader).
class SoftExitError: public std::runtime_error {
public:
	using std::runtime_error::runtime_error;
};

class SoftExitScope {
public:
	explicit SoftExitScope(bool enable);
	~SoftExitScope();
	SoftExitScope(const SoftExitScope&)            = delete;
	SoftExitScope& operator=(const SoftExitScope&) = delete;

private:
	bool m_enable;
};

[[noreturn]] void DbgExitHandler(char const* file, int line, std::string_view text);
[[noreturn]] void DbgExitIfHandler(char const* expr, char const* file, int line);
[[noreturn]] void DbgNotImplementedHandler(char const* expr, char const* file, int line);

} // namespace Common

#ifndef KYTY_FINAL
#define EXIT_IF(x) ((x) ? Common::DbgExitIfHandler(#x, __FILE__, __LINE__) : (void)0)
#else
#define EXIT_IF(x) ((void)(false && (x)))
#endif
#define EXIT(...) Common::DbgExitHandler(__FILE__, __LINE__, ::fmt::sprintf(__VA_ARGS__))
#define EXIT_NOT_IMPLEMENTED(x)                                                                    \
	((x) ? Common::DbgNotImplementedHandler(#x, __FILE__, __LINE__) : (void)0)

#endif /* KYTY_COMMON_ASSERT_H_ */
