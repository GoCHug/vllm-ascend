// platform_probe.cpp — 对照 Ascend910_9382（A3）的 ini 规格与 GetCoreMemSize 返回值
#include "platform/platform_ascendc.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>

using namespace platform_ascendc;

namespace {

constexpr const char *kSoc = "Ascend910_9382";

struct Row {
    const char *name;
    const char *section;
    const char *iniKey;
    CoreMemType type;
};

// ini 键与 CoreMemType 的对应；顺序即打印顺序
const Row kRows[] = {
    {"UB", "[AICoreSpec]", "ub_size", CoreMemType::UB},
    {"L1", "[AICoreSpec]", "l1_size", CoreMemType::L1},
    {"L0_A", "[AICoreSpec]", "l0_a_size", CoreMemType::L0_A},
    {"L0_B", "[AICoreSpec]", "l0_b_size", CoreMemType::L0_B},
    {"L0_C", "[AICoreSpec]", "l0_c_size", CoreMemType::L0_C},
    {"BT", "[AICoreSpec]", "bt_size", CoreMemType::BT},
    {"FB", "[AICoreSpec]", "fb0_size", CoreMemType::FB},
    {"L2", "[SoCInfo]", "l2_size", CoreMemType::L2},
};

std::string IniPath(const std::string &soc)
{
    const char *env = std::getenv("ASCEND_HOME_PATH");
    const std::string root = env != nullptr ? env : "/usr/local/Ascend/cann";
#if defined(__aarch64__)
    const std::string arch = "aarch64-linux";
#elif defined(__x86_64__)
    const std::string arch = "x86_64-linux";
#else
#error "unsupported host architecture"
#endif
    return root + "/" + arch + "/data/platform_config/" + soc + ".ini";
}

// 极简 ini 解析：只收数值型 kv，键拼成 "section.key"
std::map<std::string, long long> ReadIni(const std::string &path)
{
    std::map<std::string, long long> kv;
    std::ifstream in(path);
    std::string line;
    std::string section;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (line[0] == '[') {
            section = line;
            continue;
        }
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        try {
            kv[section + "." + line.substr(0, eq)] = std::stoll(line.substr(eq + 1));
        } catch (...) {
            // 非数值字段（如 core_type_list）忽略
        }
    }
    return kv;
}

long long Lookup(const std::map<std::string, long long> &kv, const std::string &key)
{
    const auto it = kv.find(key);
    return it == kv.end() ? -1 : it->second;
}

// 人类可读：B / KB / MB / GB
std::string Human(long long bytes)
{
    const bool neg = bytes < 0;
    const unsigned long long v =
        neg ? static_cast<unsigned long long>(-bytes) : static_cast<unsigned long long>(bytes);
    char buf[32] = {0};
    if (v < 1024ULL) {
        snprintf(buf, sizeof(buf), "%llu B", v);
    } else if (v < 1024ULL * 1024ULL) {
        snprintf(buf, sizeof(buf), "%.2f KB", static_cast<double>(v) / 1024.0);
    } else if (v < 1024ULL * 1024ULL * 1024ULL) {
        snprintf(buf, sizeof(buf), "%.2f MB", static_cast<double>(v) / (1024.0 * 1024.0));
    } else {
        snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(v) / (1024.0 * 1024.0 * 1024.0));
    }
    return (neg ? std::string("-") : std::string()) + buf;
}

}  // namespace

int main()
{
    PlatformAscendC *plat = PlatformAscendCManager::GetInstance(kSoc);
    if (plat == nullptr) {
        printf("取不到 %s 的平台 profile\n", kSoc);
        return 1;
    }

    const std::string iniPath = IniPath(kSoc);
    const auto ini = ReadIni(iniPath);

    printf("soc  = %s\n", kSoc);
    printf("ini  = %s%s\n", iniPath.c_str(), ini.empty() ? "   <未找到>" : "");
    printf("核数   AIC = %u    AIV = %u\n\n", plat->GetCoreNumAic(), plat->GetCoreNumAiv());

    printf("%-6s %14s %16s %12s\n", "存储", "ini 规格", "接口返回", "差");
    printf("--------------------------------------------------\n");
    for (const Row &row : kRows) {
        uint64_t usable = 0;
        plat->GetCoreMemSize(row.type, usable);
        const long long spec = Lookup(ini, std::string(row.section) + "." + row.iniKey);
        const std::string runtime = Human(static_cast<long long>(usable));
        if (spec >= 0) {
            const std::string iniStr = Human(spec);
            const std::string diffStr = Human(static_cast<long long>(usable) - spec);
            printf("%-6s %14s %16s %12s\n", row.name, iniStr.c_str(), runtime.c_str(), diffStr.c_str());
        } else {
            printf("%-6s %14s %16s %12s\n", row.name, "-", runtime.c_str(), "-");
        }
    }
    return 0;
}
