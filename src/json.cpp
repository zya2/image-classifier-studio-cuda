#include "json.h"
#include <cctype>
#include <cstdio>
#include <cmath>

namespace {
struct Parser {
    const char* p;
    const char* end;
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("JSON parse error: ") + m); }
    char peek() { ws(); return p < end ? *p : '\0'; }
    void expect(char c) { if (peek() != c) fail("unexpected character"); ++p; }

    static void appendUtf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
        else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    }
    unsigned hex4() {
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) {
            if (p >= end) fail("bad \\u escape");
            char c = *p++; v <<= 4;
            if (c >= '0' && c <= '9') v += (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') v += (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v += (unsigned)(c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }
    std::string parseString() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            unsigned char c = (unsigned char)*p++;
            if (c == '\\') {
                if (p >= end) fail("bad escape");
                char e = *p++;
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        unsigned cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 1 < end && p[0] == '\\' && p[1] == 'u') {
                            p += 2; unsigned lo = hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        appendUtf8(out, cp);
                        break;
                    }
                    default: fail("unknown escape");
                }
            } else out += (char)c;
        }
        if (p >= end) fail("unterminated string");
        ++p; // closing quote
        return out;
    }
    Json value() {
        char c = peek();
        if (c == '{') {
            ++p; Json j = Json::makeObj();
            if (peek() == '}') { ++p; return j; }
            while (true) {
                std::string k = parseString();
                expect(':');
                j.obj[k] = value();
                char n = peek();
                if (n == ',') { ++p; continue; }
                if (n == '}') { ++p; return j; }
                fail("expected , or }");
            }
        }
        if (c == '[') {
            ++p; Json j = Json::makeArr();
            if (peek() == ']') { ++p; return j; }
            while (true) {
                j.arr.push_back(value());
                char n = peek();
                if (n == ',') { ++p; continue; }
                if (n == ']') { ++p; return j; }
                fail("expected , or ]");
            }
        }
        if (c == '"') { Json j; j.type = Json::Str; j.str = parseString(); return j; }
        if (c == 't') { if (end - p >= 4 && std::string(p, p + 4) == "true") { p += 4; Json j; j.type = Json::Bool; j.b = true; return j; } fail("bad literal"); }
        if (c == 'f') { if (end - p >= 5 && std::string(p, p + 5) == "false") { p += 5; Json j; j.type = Json::Bool; j.b = false; return j; } fail("bad literal"); }
        if (c == 'n') { if (end - p >= 4 && std::string(p, p + 4) == "null") { p += 4; return Json(); } fail("bad literal"); }
        // number
        const char* start = p;
        if (p < end && (*p == '-' || *p == '+')) ++p;
        bool any = false;
        while (p < end && (std::isdigit((unsigned char)*p) || *p == '.' || *p == 'e' || *p == 'E' || *p == '-' || *p == '+')) { ++p; any = true; }
        if (!any) fail("unexpected character");
        Json j; j.type = Json::Num;
        j.num = std::stod(std::string(start, p));
        return j;
    }
};

void escapeInto(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); out += buf; }
                else out += (char)c;
        }
    }
    out += '"';
}
void writeInto(std::string& out, const Json& j) {
    switch (j.type) {
        case Json::Null: out += "null"; break;
        case Json::Bool: out += j.b ? "true" : "false"; break;
        case Json::Num: {
            double v = j.num;
            if (!std::isfinite(v)) { out += "null"; break; }
            double r = std::fabs(v) < 1e10 ? std::round(v * 1e6) / 1e6 : v;   // same rounding as HTML save
            if (r == std::floor(r) && std::fabs(r) < 1e15) { char buf[32]; std::snprintf(buf, sizeof buf, "%lld", (long long)r); out += buf; }
            else { char buf[40]; std::snprintf(buf, sizeof buf, "%.6f", r); std::string s = buf; while (!s.empty() && s.back() == '0') s.pop_back(); if (!s.empty() && s.back() == '.') s.pop_back(); out += s; }
            break;
        }
        case Json::Str: escapeInto(out, j.str); break;
        case Json::Arr: {
            out += '[';
            for (size_t i = 0; i < j.arr.size(); ++i) { if (i) out += ','; writeInto(out, j.arr[i]); }
            out += ']';
            break;
        }
        case Json::Obj: {
            out += '{';
            bool first = true;
            for (auto& kv : j.obj) { if (!first) out += ','; first = false; escapeInto(out, kv.first); out += ':'; writeInto(out, kv.second); }
            out += '}';
            break;
        }
    }
}
} // namespace

Json jsonParse(const std::string& text) {
    Parser ps{ text.data(), text.data() + text.size() };
    // skip UTF-8 BOM
    if (text.size() >= 3 && (unsigned char)text[0] == 0xEF && (unsigned char)text[1] == 0xBB && (unsigned char)text[2] == 0xBF) ps.p += 3;
    Json j = ps.value();
    return j;
}
std::string jsonStringify(const Json& j) { std::string out; writeInto(out, j); return out; }
