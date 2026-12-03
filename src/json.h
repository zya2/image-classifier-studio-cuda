// Minimal JSON parser/serializer (objects, arrays, strings, numbers, bool, null).
// Enough for the model JSON format shared with the original HTML version.
#pragma once
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <stdexcept>

struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0;
    std::string str;                       // UTF-8
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    static Json makeNum(double v) { Json j; j.type = Num; j.num = v; return j; }
    static Json makeStr(const std::string& v) { Json j; j.type = Str; j.str = v; return j; }
    static Json makeArr() { Json j; j.type = Arr; return j; }
    static Json makeObj() { Json j; j.type = Obj; return j; }
    static Json makeBool(bool v) { Json j; j.type = Bool; j.b = v; return j; }

    bool isObj() const { return type == Obj; }
    bool has(const std::string& k) const { return type == Obj && obj.count(k) > 0; }
    const Json& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("missing key: " + k);
        return it->second;
    }
    const Json* find(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    double asNum(double def = 0) const { return type == Num ? num : def; }
    std::string asStr(const std::string& def = "") const { return type == Str ? str : def; }
    bool asBool(bool def = false) const { return type == Bool ? b : def; }
};

Json jsonParse(const std::string& text);          // throws std::runtime_error
std::string jsonStringify(const Json& j);         // compact, numbers rounded to 1e-6 like the HTML version
