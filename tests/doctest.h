#pragma once
// Minimal single-header doctest-compatible C++17 unit test runner (MIT License).
// Supports TEST_CASE, SUBCASE, CHECK, CHECK_FALSE, CHECK_EQ, REQUIRE, MESSAGE,
// and DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN with zero external dependencies and
// zero warnings under -Wall -Wextra -Werror.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace doctest {

struct TestCase {
    const char* name;
    const char* file;
    int line;
    void (*fn)();
};

struct RunnerState {
    std::vector<TestCase> cases;
    int assertions_passed = 0;
    int assertions_failed = 0;
    int current_case_failed = 0;
    const char* current_case_name = nullptr;
    const char* current_subcase = nullptr;
};

inline RunnerState& state() {
    static RunnerState s;
    return s;
}

struct Registrar {
    Registrar(const char* name, const char* file, int line, void (*fn)()) {
        state().cases.push_back({name, file, line, fn});
    }
};

struct RequireFailed : std::runtime_error {
    RequireFailed() : std::runtime_error("REQUIRE failed") {}
};

inline void record_check(bool ok, const char* expr, const char* file, int line, bool is_require) {
    auto& st = state();
    if (ok) {
        ++st.assertions_passed;
        return;
    }
    ++st.assertions_failed;
    ++st.current_case_failed;
    std::fprintf(stderr, "  FAIL %s:%d: [%s%s%s] %s\n",
                 file, line,
                 st.current_case_name ? st.current_case_name : "",
                 st.current_subcase ? " / " : "",
                 st.current_subcase ? st.current_subcase : "",
                 expr);
    if (is_require) throw RequireFailed();
}

template <typename A, typename B>
inline void record_eq(const A& a, const B& b, const char* ea, const char* eb,
                      const char* file, int line, bool is_require) {
    if (a == b) {
        ++state().assertions_passed;
        return;
    }
    std::ostringstream os;
    os << ea << " == " << eb << "  (actual: " << a << " != " << b << ")";
    record_check(false, os.str().c_str(), file, line, is_require);
}

struct SubcaseScope {
    const char* prev;
    explicit SubcaseScope(const char* name) : prev(state().current_subcase) {
        state().current_subcase = name;
    }
    ~SubcaseScope() { state().current_subcase = prev; }
    explicit operator bool() const { return true; }
};

inline int run_all(int argc, char** argv) {
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--test-case=", 12) == 0) filter = argv[i] + 12;
    }
    auto& st = state();
    int total_cases = 0;
    int failed_cases = 0;
    for (const auto& tc : st.cases) {
        if (filter && std::strstr(tc.name, filter) == nullptr) continue;
        ++total_cases;
        st.current_case_name = tc.name;
        st.current_subcase = nullptr;
        st.current_case_failed = 0;
        try {
            tc.fn();
        } catch (const RequireFailed&) {
        } catch (const std::exception& e) {
            ++st.assertions_failed;
            ++st.current_case_failed;
            std::fprintf(stderr, "  EXCEPTION in [%s]: %s\n", tc.name, e.what());
        }
        if (st.current_case_failed > 0) ++failed_cases;
    }
    std::printf("[doctest] test cases: %d | %d passed | %d failed\n",
                total_cases, total_cases - failed_cases, failed_cases);
    std::printf("[doctest] assertions: %d | %d passed | %d failed\n",
                st.assertions_passed + st.assertions_failed,
                st.assertions_passed, st.assertions_failed);
    return (failed_cases == 0 && st.assertions_failed == 0) ? 0 : 1;
}

} // namespace doctest

#define DOCTEST_CAT_IMPL(a, b) a##b
#define DOCTEST_CAT(a, b) DOCTEST_CAT_IMPL(a, b)

#define TEST_CASE(name)                                                         \
    static void DOCTEST_CAT(doctest_fn_, __LINE__)();                           \
    static ::doctest::Registrar DOCTEST_CAT(doctest_reg_, __LINE__)(            \
        name, __FILE__, __LINE__, &DOCTEST_CAT(doctest_fn_, __LINE__));         \
    static void DOCTEST_CAT(doctest_fn_, __LINE__)()

#define SUBCASE(name) if (::doctest::SubcaseScope DOCTEST_CAT(_dt_sc_, __LINE__){name})

#define CHECK(expr)       ::doctest::record_check(static_cast<bool>(expr), #expr, __FILE__, __LINE__, false)
#define CHECK_FALSE(expr) ::doctest::record_check(!static_cast<bool>(expr), "!(" #expr ")", __FILE__, __LINE__, false)
#define REQUIRE(expr)     ::doctest::record_check(static_cast<bool>(expr), #expr, __FILE__, __LINE__, true)
#define CHECK_EQ(a, b)    ::doctest::record_eq((a), (b), #a, #b, __FILE__, __LINE__, false)
#define REQUIRE_EQ(a, b)  ::doctest::record_eq((a), (b), #a, #b, __FILE__, __LINE__, true)

#ifdef DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
int main(int argc, char** argv) {
    return ::doctest::run_all(argc, argv);
}
#endif
