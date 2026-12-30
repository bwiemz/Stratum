#include "stratum/scripting/script_vm.hpp"

#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/scripting/blueprint_compiler.hpp"
#include "stratum/scripting/blueprint_debugger.hpp"
#include "stratum/scripting/blueprint_graph.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratum::scripting {

namespace {

constexpr uint32_t kMaxUserVars = 32u;
constexpr uint32_t kTempRegBase = 32u;
constexpr uint32_t kMaxTotalRegs = ScriptVmInstance::kMaxRegisters; // 64

// --- Lexer Tokens ---

enum class TokKind : uint8_t {
    Eof = 0,
    Ident,
    Number,
    String,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semicolon,
    Plus,
    Minus,
    Star,
    Slash,
    Bang,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Newline
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string_view text;
    double number = 0.0;
    uint32_t line = 1;
};

class Lexer {
public:
    explicit Lexer(std::string_view src) noexcept : src_(src) {}

    Result<std::vector<Token>> tokenize() {
        std::vector<Token> tokens;
        tokens.reserve(std::min<size_t>(src_.size() / 3 + 16, 32768));

        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r') {
                ++pos_;
                continue;
            }
            if (c == '\n') {
                if (tokens.empty() || tokens.back().kind != TokKind::Newline) {
                    tokens.push_back(Token{TokKind::Newline, src_.substr(pos_, 1), 0.0, line_});
                }
                ++pos_;
                ++line_;
                continue;
            }
            if (c == '#') {
                while (pos_ < src_.size() && src_[pos_] != '\n') {
                    ++pos_;
                }
                continue;
            }
            if (c == '/' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '/') {
                pos_ += 2;
                while (pos_ < src_.size() && src_[pos_] != '\n') {
                    ++pos_;
                }
                continue;
            }
            if (c == '/' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '*') {
                pos_ += 2;
                bool closed = false;
                while (pos_ + 1 < src_.size()) {
                    if (src_[pos_] == '\n') {
                        ++line_;
                    }
                    if (src_[pos_] == '*' && src_[pos_ + 1] == '/') {
                        pos_ += 2;
                        closed = true;
                        break;
                    }
                    ++pos_;
                }
                if (!closed) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Unterminated block comment"));
                }
                continue;
            }

            if (c == '"') {
                const uint32_t tok_line = line_;
                ++pos_;
                const size_t start = pos_;
                while (pos_ < src_.size() && src_[pos_] != '"') {
                    if (src_[pos_] == '\\' && pos_ + 1 < src_.size()) {
                        pos_ += 2;
                        continue;
                    }
                    if (src_[pos_] == '\n') {
                        return std::unexpected(make_error(ErrorCode::ParseError,
                            "Unterminated string literal on line " + std::to_string(tok_line)));
                    }
                    ++pos_;
                }
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Unterminated string literal on line " + std::to_string(tok_line)));
                }
                const std::string_view lit = src_.substr(start, pos_ - start);
                ++pos_;
                tokens.push_back(Token{TokKind::String, lit, 0.0, tok_line});
                continue;
            }

            if (std::isdigit(static_cast<unsigned char>(c)) ||
                (c == '.' && pos_ + 1 < src_.size() &&
                 std::isdigit(static_cast<unsigned char>(src_[pos_ + 1])))) {
                const size_t start = pos_;
                double val = 0.0;
                const char* begin_p = src_.data() + pos_;
                const char* end_p = src_.data() + src_.size();
                auto fc = stratum::core::from_chars_fp(begin_p, end_p, val);
                if (fc.ec != std::errc{} || !std::isfinite(val)) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Invalid numeric literal on line " + std::to_string(line_)));
                }
                pos_ = static_cast<size_t>(fc.ptr - src_.data());
                tokens.push_back(Token{TokKind::Number, src_.substr(start, pos_ - start), val, line_});
                continue;
            }

            if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
                const size_t start = pos_;
                while (pos_ < src_.size()) {
                    const char ch = src_[pos_];
                    if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '_') {
                        ++pos_;
                    } else {
                        break;
                    }
                }
                tokens.push_back(Token{TokKind::Ident, src_.substr(start, pos_ - start), 0.0, line_});
                continue;
            }

            const char next = (pos_ + 1 < src_.size()) ? src_[pos_ + 1] : '\0';
            auto push2 = [&](TokKind k) {
                tokens.push_back(Token{k, src_.substr(pos_, 2), 0.0, line_});
                pos_ += 2;
            };
            auto push1 = [&](TokKind k) {
                tokens.push_back(Token{k, src_.substr(pos_, 1), 0.0, line_});
                pos_ += 1;
            };

            if (c == '=' && next == '=') { push2(TokKind::Eq); continue; }
            if (c == '!' && next == '=') { push2(TokKind::Ne); continue; }
            if (c == '<' && next == '=') { push2(TokKind::Le); continue; }
            if (c == '>' && next == '=') { push2(TokKind::Ge); continue; }
            if (c == '+' && next == '=') { push2(TokKind::PlusAssign); continue; }
            if (c == '-' && next == '=') { push2(TokKind::MinusAssign); continue; }
            if (c == '*' && next == '=') { push2(TokKind::StarAssign); continue; }
            if (c == '/' && next == '=') { push2(TokKind::SlashAssign); continue; }

            switch (c) {
                case '(': push1(TokKind::LParen); break;
                case ')': push1(TokKind::RParen); break;
                case '{': push1(TokKind::LBrace); break;
                case '}': push1(TokKind::RBrace); break;
                case '[': push1(TokKind::LBracket); break;
                case ']': push1(TokKind::RBracket); break;
                case ',': push1(TokKind::Comma); break;
                case ':': push1(TokKind::Colon); break;
                case ';': push1(TokKind::Semicolon); break;
                case '+': push1(TokKind::Plus); break;
                case '-': push1(TokKind::Minus); break;
                case '*': push1(TokKind::Star); break;
                case '/': push1(TokKind::Slash); break;
                case '!': push1(TokKind::Bang); break;
                case '=': push1(TokKind::Assign); break;
                case '<': push1(TokKind::Lt); break;
                case '>': push1(TokKind::Gt); break;
                default:
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        std::string("Unexpected character '") + c + "' on line " + std::to_string(line_)));
            }
        }

        tokens.push_back(Token{TokKind::Eof, {}, 0.0, line_});
        return tokens;
    }

private:
    std::string_view src_;
    size_t pos_ = 0;
    uint32_t line_ = 1;
};

// --- Bytecode Emitter ---

class ProgramBuilder {
public:
    ScriptProgram prog;

    Result<uint32_t> add_const(float v) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(prog.const_floats.size()); ++i) {
            if (prog.const_floats[i] == v) {
                return i;
            }
        }
        if (prog.const_floats.size() >= 65536u) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Too many float constants in script"));
        }
        const uint32_t idx = static_cast<uint32_t>(prog.const_floats.size());
        prog.const_floats.push_back(v);
        return idx;
    }

    Result<uint32_t> add_string(std::string_view s) {
        if (s.size() > 4096u) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "String literal exceeds 4096 bytes"));
        }
        for (uint32_t i = 0; i < static_cast<uint32_t>(prog.string_offsets.size()); ++i) {
            const char* existing = prog.get_string(i);
            if (std::string_view(existing) == s) {
                return i;
            }
        }
        if (prog.string_offsets.size() >= ScriptVm::kMaxStrings) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Exceeded maximum string literal count in script"));
        }
        const uint32_t offset = static_cast<uint32_t>(prog.string_pool.size());
        prog.string_offsets.push_back(offset);
        for (char c : s) {
            prog.string_pool.push_back(c);
        }
        prog.string_pool.push_back('\0');
        return static_cast<uint32_t>(prog.string_offsets.size() - 1);
    }

    Result<uint8_t> declare_or_get_var(std::string_view name, float initial_val = 0.0f,
                                         bool set_initial = false) {
        const uint64_t h = fnv1a_64(name);
        for (VmVarInit& v : prog.var_inits) {
            if (v.name_hash == h) {
                if (set_initial) {
                    v.initial_value = initial_val;
                }
                return static_cast<uint8_t>(v.reg_idx);
            }
        }
        if (prog.var_inits.size() >= kMaxUserVars) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Exceeded maximum 32 script variables"));
        }
        const uint16_t reg = static_cast<uint16_t>(prog.var_inits.size());
        prog.var_inits.push_back(VmVarInit{h, reg, 0, initial_val});
        prog.register_count = std::max<uint32_t>(prog.register_count, static_cast<uint32_t>(reg + 1));
        return static_cast<uint8_t>(reg);
    }

    [[nodiscard]] int32_t find_var(std::string_view name) const noexcept {
        const uint64_t h = fnv1a_64(name);
        for (const VmVarInit& v : prog.var_inits) {
            if (v.name_hash == h) {
                return static_cast<int32_t>(v.reg_idx);
            }
        }
        return -1;
    }

    Result<uint32_t> emit(VmOp op, uint8_t dst = 0, uint8_t src_a = 0,
                          uint8_t src_b = 0, uint32_t imm = 0) {
        if (prog.code.size() >= ScriptVm::kMaxInstructions) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Script bytecode exceeds maximum instruction limit"));
        }
        const uint32_t idx = static_cast<uint32_t>(prog.code.size());
        prog.code.push_back(VmInstruction{op, dst, src_a, src_b, imm});
        return idx;
    }

    Result<uint8_t> alloc_temp() {
        if (kTempRegBase + temp_depth_ >= kMaxTotalRegs) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Expression nesting exceeds temporary register limit"));
        }
        const uint8_t reg = static_cast<uint8_t>(kTempRegBase + temp_depth_);
        ++temp_depth_;
        prog.register_count = std::max<uint32_t>(prog.register_count, static_cast<uint32_t>(reg + 1));
        return reg;
    }

    void free_temp(uint8_t expected_reg) noexcept {
        if (temp_depth_ > 0 && kTempRegBase + temp_depth_ - 1 == expected_reg) {
            --temp_depth_;
        }
    }

    void reset_temps() noexcept { temp_depth_ = 0; }

private:
    uint32_t temp_depth_ = 0;
};

// --- Recursive Descent Compiler for .stscript ---

class ScriptParser {
public:
    ScriptParser(const std::vector<Token>& tokens, ProgramBuilder& builder) noexcept
        : tokens_(tokens), builder_(builder) {}

    Status parse_program() {
        std::vector<std::vector<Token>> top_level_chunks;

        // Collect blocks or top-level statements
        while (!at_eof()) {
            skip_separators();
            if (at_eof()) {
                break;
            }

            if (check_ident("on_init")) {
                advance();
                if (builder_.prog.on_init_pc != UINT32_MAX) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Duplicate on_init block"));
                }
                builder_.prog.on_init_pc = static_cast<uint32_t>(builder_.prog.code.size());
                if (auto st = parse_block(0); !st) return st;
                if (auto st = builder_.emit(VmOp::Return); !st) return std::unexpected(st.error());
            } else if (check_ident("on_update")) {
                advance();
                if (builder_.prog.on_update_pc != UINT32_MAX) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Duplicate on_update block"));
                }
                builder_.prog.on_update_pc = static_cast<uint32_t>(builder_.prog.code.size());
                if (auto st = parse_block(0); !st) return st;
                if (auto st = builder_.emit(VmOp::Return); !st) return std::unexpected(st.error());
            } else if (check_ident("on_action") || check_ident("on_action_held")) {
                const bool on_hold = (peek().text == "on_action_held");
                advance();
                if (!match(TokKind::LParen)) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected '(' after on_action on line " + std::to_string(peek().line)));
                }
                std::string_view action_name;
                if (peek().kind == TokKind::String || peek().kind == TokKind::Ident) {
                    action_name = peek().text;
                    advance();
                } else {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected action name string in on_action(...)"));
                }
                if (!match(TokKind::RParen)) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected ')' after action name"));
                }
                auto str_res = builder_.add_string(action_name);
                if (!str_res) return std::unexpected(str_res.error());
                const uint32_t entry_pc = static_cast<uint32_t>(builder_.prog.code.size());
                if (auto st = parse_block(0); !st) return st;
                if (auto st = builder_.emit(VmOp::Return); !st) return std::unexpected(st.error());
                builder_.prog.action_hooks.push_back(VmActionHook{*str_res, entry_pc, on_hold});
            } else if (check_ident("let") || check_ident("var")) {
                if (auto st = parse_var_decl(true); !st) return st;
            } else {
                // Top-level rules outside explicit hooks are compiled into on_update
                if (builder_.prog.on_update_pc == UINT32_MAX) {
                    builder_.prog.on_update_pc = static_cast<uint32_t>(builder_.prog.code.size());
                }
                while (!at_eof() && !check_ident("on_init") && !check_ident("on_update") &&
                       !check_ident("on_action") && !check_ident("on_action_held")) {
                    skip_separators();
                    if (at_eof() || check_ident("on_init") || check_ident("on_update") ||
                        check_ident("on_action") || check_ident("on_action_held")) {
                        break;
                    }
                    if (auto st = parse_statement(0); !st) return st;
                }
                if (auto st = builder_.emit(VmOp::Return); !st) return std::unexpected(st.error());
            }
        }
        return {};
    }

    // Also used by JSON compiler to compile string expressions!
    Result<uint8_t> compile_standalone_expr() {
        auto r = parse_expr(0);
        if (!r) return r;
        skip_separators();
        if (!at_eof()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Unexpected trailing tokens in expression: " + std::string(peek().text)));
        }
        return r;
    }

private:
    const std::vector<Token>& tokens_;
    ProgramBuilder& builder_;
    size_t pos_ = 0;

    [[nodiscard]] const Token& peek(size_t offset = 0) const noexcept {
        const size_t i = pos_ + offset;
        if (i >= tokens_.size()) {
            return tokens_.back();
        }
        return tokens_[i];
    }

    [[nodiscard]] bool at_eof() const noexcept {
        return peek().kind == TokKind::Eof;
    }

    const Token& advance() noexcept {
        const Token& t = peek();
        if (pos_ + 1 < tokens_.size()) {
            ++pos_;
        }
        return t;
    }

    bool match(TokKind k) noexcept {
        if (peek().kind == k) {
            advance();
            return true;
        }
        return false;
    }

    bool check_ident(std::string_view kw) const noexcept {
        return peek().kind == TokKind::Ident && peek().text == kw;
    }

    void skip_separators() noexcept {
        while (peek().kind == TokKind::Newline || peek().kind == TokKind::Semicolon) {
            advance();
        }
    }

    Status parse_block(uint32_t depth) {
        if (depth >= ScriptVm::kMaxNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Script block nesting exceeds limit"));
        }
        while (peek().kind == TokKind::Newline) {
            advance();
        }

        if (match(TokKind::LBrace)) {
            while (!at_eof() && peek().kind != TokKind::RBrace) {
                skip_separators();
                if (peek().kind == TokKind::RBrace) {
                    break;
                }
                if (auto st = parse_statement(depth + 1); !st) return st;
            }
            if (!match(TokKind::RBrace)) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Expected '}' to close block"));
            }
            return {};
        }

        if (match(TokKind::Colon)) {
            while (!at_eof() && !check_ident("end") && !check_ident("else")) {
                skip_separators();
                if (at_eof() || check_ident("end") || check_ident("else")) {
                    break;
                }
                if (auto st = parse_statement(depth + 1); !st) return st;
            }
            if (check_ident("end")) {
                advance();
            } else if (!check_ident("else")) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Expected 'end' to close ':' block"));
            }
            return {};
        }

        return std::unexpected(make_error(ErrorCode::ParseError,
            "Expected '{' or ':' to open block on line " + std::to_string(peek().line)));
    }

    Status parse_var_decl(bool allow_runtime_assign) {
        advance(); // consume 'let' or 'var'
        if (peek().kind != TokKind::Ident) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Expected variable name after let/var"));
        }
        const std::string_view name = peek().text;
        advance();

        float init_val = 0.0f;
        bool has_assign = match(TokKind::Assign);
        if (has_assign) {
            // Fast check for simple constant initialization
            if (peek().kind == TokKind::Number &&
                (peek(1).kind == TokKind::Newline || peek(1).kind == TokKind::Semicolon ||
                 peek(1).kind == TokKind::Eof || peek(1).kind == TokKind::RBrace)) {
                init_val = static_cast<float>(peek().number);
                advance();
                auto reg = builder_.declare_or_get_var(name, init_val, true);
                if (!reg) return std::unexpected(reg.error());
                return {};
            }
            if (peek().kind == TokKind::Minus && peek(1).kind == TokKind::Number &&
                (peek(2).kind == TokKind::Newline || peek(2).kind == TokKind::Semicolon ||
                 peek(2).kind == TokKind::Eof || peek(2).kind == TokKind::RBrace)) {
                init_val = -static_cast<float>(peek(1).number);
                advance();
                advance();
                auto reg = builder_.declare_or_get_var(name, init_val, true);
                if (!reg) return std::unexpected(reg.error());
                return {};
            }
        }

        auto reg = builder_.declare_or_get_var(name, init_val, true);
        if (!reg) return std::unexpected(reg.error());

        if (has_assign && allow_runtime_assign) {
            auto expr_reg = parse_expr(0);
            if (!expr_reg) return std::unexpected(expr_reg.error());
            if (*expr_reg != *reg) {
                if (auto st = builder_.emit(VmOp::Move, *reg, *expr_reg); !st) {
                    return std::unexpected(st.error());
                }
            }
            builder_.reset_temps();
        }
        return {};
    }

    Status parse_statement(uint32_t depth) {
        if (depth >= ScriptVm::kMaxNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Statement nesting exceeds limit"));
        }
        builder_.reset_temps();

        if (check_ident("let") || check_ident("var")) {
            return parse_var_decl(true);
        }

        if (check_ident("if")) {
            return parse_if(depth);
        }

        if (check_ident("set_pos")) {
            return parse_vec3_cmd(VmOp::SetPos);
        }
        if (check_ident("add_pos")) {
            return parse_vec3_cmd(VmOp::AddPos);
        }
        if (check_ident("set_vel")) {
            return parse_vec3_cmd(VmOp::SetVel);
        }
        if (check_ident("add_vel")) {
            return parse_vec3_cmd(VmOp::AddVel);
        }
        if (check_ident("apply_impulse")) {
            return parse_vec3_cmd(VmOp::ApplyImpulse);
        }
        if (check_ident("play_sound")) {
            return parse_play_sound();
        }
        if (check_ident("log")) {
            return parse_log();
        }

        // Assignment: ident (= | += | -= | *= | /=) expr
        if (peek().kind == TokKind::Ident) {
            const std::string_view name = peek().text;
            const TokKind op_tok = peek(1).kind;
            if (op_tok == TokKind::Assign || op_tok == TokKind::PlusAssign ||
                op_tok == TokKind::MinusAssign || op_tok == TokKind::StarAssign ||
                op_tok == TokKind::SlashAssign) {
                advance();
                advance();
                auto var_reg = builder_.declare_or_get_var(name, 0.0f, false);
                if (!var_reg) return std::unexpected(var_reg.error());

                auto rhs_reg = parse_expr(0);
                if (!rhs_reg) return std::unexpected(rhs_reg.error());

                if (op_tok == TokKind::Assign) {
                    if (auto st = builder_.emit(VmOp::Move, *var_reg, *rhs_reg); !st) {
                        return std::unexpected(st.error());
                    }
                } else {
                    VmOp bin_op = VmOp::Add;
                    if (op_tok == TokKind::MinusAssign) bin_op = VmOp::Sub;
                    else if (op_tok == TokKind::StarAssign) bin_op = VmOp::Mul;
                    else if (op_tok == TokKind::SlashAssign) bin_op = VmOp::Div;
                    if (auto st = builder_.emit(bin_op, *var_reg, *var_reg, *rhs_reg); !st) {
                        return std::unexpected(st.error());
                    }
                }
                builder_.reset_temps();
                return {};
            }
        }

        return std::unexpected(make_error(ErrorCode::ParseError,
            "Unexpected statement starting with '" + std::string(peek().text) +
            "' on line " + std::to_string(peek().line)));
    }

    Status parse_if(uint32_t depth) {
        advance(); // consume 'if'
        auto cond_reg = parse_expr(0);
        if (!cond_reg) return std::unexpected(cond_reg.error());

        auto jfalse_res = builder_.emit(VmOp::JumpIfFalse, 0, *cond_reg, 0, 0);
        if (!jfalse_res) return std::unexpected(jfalse_res.error());
        const uint32_t jfalse_pc = *jfalse_res;
        builder_.reset_temps();

        // Parse then-block
        while (peek().kind == TokKind::Newline) {
            advance();
        }
        const bool used_colon = (peek().kind == TokKind::Colon);
        if (auto st = parse_block(depth + 1); !st) return st;

        while (peek().kind == TokKind::Newline) {
            advance();
        }

        if (check_ident("else")) {
            advance();
            auto jmp_end_res = builder_.emit(VmOp::Jump, 0, 0, 0, 0);
            if (!jmp_end_res) return std::unexpected(jmp_end_res.error());
            const uint32_t jmp_end_pc = *jmp_end_res;

            builder_.prog.code[jfalse_pc].imm = static_cast<uint32_t>(builder_.prog.code.size());

            // Support `else if ...` or `else { ... }` or `else: ... end`
            if (check_ident("if")) {
                if (auto st = parse_if(depth + 1); !st) return st;
            } else {
                if (auto st = parse_block(depth + 1); !st) return st;
                (void)used_colon;
            }
            builder_.prog.code[jmp_end_pc].imm = static_cast<uint32_t>(builder_.prog.code.size());
        } else {
            builder_.prog.code[jfalse_pc].imm = static_cast<uint32_t>(builder_.prog.code.size());
        }

        return {};
    }

    Status parse_vec3_cmd(VmOp op) {
        advance(); // command name
        if (!match(TokKind::LParen)) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Expected '(' after vector command on line " + std::to_string(peek().line)));
        }
        auto rx = parse_expr(0);
        if (!rx) return std::unexpected(rx.error());
        if (!match(TokKind::Comma)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' in vector command"));
        }
        auto ry = parse_expr(0);
        if (!ry) return std::unexpected(ry.error());
        if (!match(TokKind::Comma)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' in vector command"));
        }
        auto rz = parse_expr(0);
        if (!rz) return std::unexpected(rz.error());
        if (!match(TokKind::RParen)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ')' after vector command"));
        }
        if (auto st = builder_.emit(op, *rx, *ry, *rz); !st) {
            return std::unexpected(st.error());
        }
        builder_.reset_temps();
        return {};
    }

    Status parse_play_sound() {
        advance(); // play_sound
        if (!match(TokKind::LParen)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '(' after play_sound"));
        }
        if (peek().kind != TokKind::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected string URI in play_sound"));
        }
        auto str_idx = builder_.add_string(peek().text);
        if (!str_idx) return std::unexpected(str_idx.error());
        advance();

        uint8_t vol_reg = 0;
        uint8_t pitch_reg = 0;
        if (match(TokKind::Comma)) {
            auto vr = parse_expr(0);
            if (!vr) return std::unexpected(vr.error());
            vol_reg = *vr;
        } else {
            auto vr = builder_.alloc_temp();
            if (!vr) return std::unexpected(vr.error());
            auto c = builder_.add_const(1.0f);
            if (!c) return std::unexpected(c.error());
            if (auto st = builder_.emit(VmOp::LoadConst, *vr, 0, 0, *c); !st) return std::unexpected(st.error());
            vol_reg = *vr;
        }

        if (match(TokKind::Comma)) {
            auto pr = parse_expr(0);
            if (!pr) return std::unexpected(pr.error());
            pitch_reg = *pr;
        } else {
            auto pr = builder_.alloc_temp();
            if (!pr) return std::unexpected(pr.error());
            auto c = builder_.add_const(1.0f);
            if (!c) return std::unexpected(c.error());
            if (auto st = builder_.emit(VmOp::LoadConst, *pr, 0, 0, *c); !st) return std::unexpected(st.error());
            pitch_reg = *pr;
        }

        if (!match(TokKind::RParen)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ')' after play_sound"));
        }
        if (auto st = builder_.emit(VmOp::PlaySound, 0, vol_reg, pitch_reg, *str_idx); !st) {
            return std::unexpected(st.error());
        }
        builder_.reset_temps();
        return {};
    }

    Status parse_log() {
        advance(); // log
        if (!match(TokKind::LParen)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '(' after log"));
        }
        if (peek().kind != TokKind::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected string message in log"));
        }
        auto str_idx = builder_.add_string(peek().text);
        if (!str_idx) return std::unexpected(str_idx.error());
        advance();
        if (!match(TokKind::RParen)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ')' after log"));
        }
        if (auto st = builder_.emit(VmOp::Log, 0, 0, 0, *str_idx); !st) {
            return std::unexpected(st.error());
        }
        return {};
    }

    Result<uint8_t> parse_expr(uint32_t depth) {
        if (depth >= ScriptVm::kMaxNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Expression nesting exceeds limit"));
        }
        return parse_comparison(depth + 1);
    }

    Result<uint8_t> parse_comparison(uint32_t depth) {
        auto lhs = parse_additive(depth + 1);
        if (!lhs) return lhs;

        while (peek().kind == TokKind::Eq || peek().kind == TokKind::Ne ||
               peek().kind == TokKind::Lt || peek().kind == TokKind::Le ||
               peek().kind == TokKind::Gt || peek().kind == TokKind::Ge) {
            const TokKind k = advance().kind;
            auto rhs = parse_additive(depth + 1);
            if (!rhs) return rhs;
            VmOp op = VmOp::CmpEq;
            if (k == TokKind::Ne) op = VmOp::CmpNe;
            else if (k == TokKind::Lt) op = VmOp::CmpLt;
            else if (k == TokKind::Le) op = VmOp::CmpLe;
            else if (k == TokKind::Gt) op = VmOp::CmpGt;
            else if (k == TokKind::Ge) op = VmOp::CmpGe;

            auto dst = builder_.alloc_temp();
            if (!dst) return dst;
            if (auto st = builder_.emit(op, *dst, *lhs, *rhs); !st) return std::unexpected(st.error());
            lhs = dst;
        }
        return lhs;
    }

    Result<uint8_t> parse_additive(uint32_t depth) {
        auto lhs = parse_multiplicative(depth + 1);
        if (!lhs) return lhs;

        while (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            const TokKind k = advance().kind;
            auto rhs = parse_multiplicative(depth + 1);
            if (!rhs) return rhs;
            auto dst = builder_.alloc_temp();
            if (!dst) return dst;
            const VmOp op = (k == TokKind::Plus) ? VmOp::Add : VmOp::Sub;
            if (auto st = builder_.emit(op, *dst, *lhs, *rhs); !st) return std::unexpected(st.error());
            lhs = dst;
        }
        return lhs;
    }

    Result<uint8_t> parse_multiplicative(uint32_t depth) {
        auto lhs = parse_unary(depth + 1);
        if (!lhs) return lhs;

        while (peek().kind == TokKind::Star || peek().kind == TokKind::Slash) {
            const TokKind k = advance().kind;
            auto rhs = parse_unary(depth + 1);
            if (!rhs) return rhs;
            auto dst = builder_.alloc_temp();
            if (!dst) return dst;
            const VmOp op = (k == TokKind::Star) ? VmOp::Mul : VmOp::Div;
            if (auto st = builder_.emit(op, *dst, *lhs, *rhs); !st) return std::unexpected(st.error());
            lhs = dst;
        }
        return lhs;
    }

    Result<uint8_t> parse_unary(uint32_t depth) {
        if (depth >= ScriptVm::kMaxNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Expression nesting exceeds limit"));
        }
        if (match(TokKind::Minus)) {
            auto src = parse_unary(depth + 1);
            if (!src) return src;
            auto dst = builder_.alloc_temp();
            if (!dst) return dst;
            if (auto st = builder_.emit(VmOp::Neg, *dst, *src); !st) return std::unexpected(st.error());
            return dst;
        }
        if (match(TokKind::Bang)) {
            auto src = parse_unary(depth + 1);
            if (!src) return src;
            auto dst = builder_.alloc_temp();
            if (!dst) return dst;
            if (auto st = builder_.emit(VmOp::LogicalNot, *dst, *src); !st) return std::unexpected(st.error());
            return dst;
        }
        return parse_primary(depth + 1);
    }

    Result<uint8_t> parse_primary(uint32_t depth) {
        if (depth >= ScriptVm::kMaxNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Expression nesting exceeds limit"));
        }
        if (match(TokKind::LParen)) {
            auto inner = parse_expr(depth + 1);
            if (!inner) return inner;
            if (!match(TokKind::RParen)) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Expected ')' in expression"));
            }
            return inner;
        }

        if (peek().kind == TokKind::Number) {
            const float val = static_cast<float>(advance().number);
            auto c_idx = builder_.add_const(val);
            if (!c_idx) return std::unexpected(c_idx.error());
            auto dst = builder_.alloc_temp();
            if (!dst) return dst;
            if (auto st = builder_.emit(VmOp::LoadConst, *dst, 0, 0, *c_idx); !st) {
                return std::unexpected(st.error());
            }
            return dst;
        }

        if (peek().kind == TokKind::Ident) {
            const std::string_view name = advance().text;

            if (name == "dt") {
                auto dst = builder_.alloc_temp();
                if (!dst) return dst;
                if (auto st = builder_.emit(VmOp::LoadDt, *dst); !st) return std::unexpected(st.error());
                return dst;
            }
            if (name == "pos_x" || name == "pos_y" || name == "pos_z") {
                const uint32_t comp = (name == "pos_x") ? 0u : ((name == "pos_y") ? 1u : 2u);
                auto dst = builder_.alloc_temp();
                if (!dst) return dst;
                if (auto st = builder_.emit(VmOp::LoadPos, *dst, 0, 0, comp); !st) {
                    return std::unexpected(st.error());
                }
                return dst;
            }
            if (name == "vel_x" || name == "vel_y" || name == "vel_z") {
                const uint32_t comp = (name == "vel_x") ? 0u : ((name == "vel_y") ? 1u : 2u);
                auto dst = builder_.alloc_temp();
                if (!dst) return dst;
                if (auto st = builder_.emit(VmOp::LoadVel, *dst, 0, 0, comp); !st) {
                    return std::unexpected(st.error());
                }
                return dst;
            }
            if (name == "axis" || name == "pressed" || name == "just_pressed") {
                if (!match(TokKind::LParen)) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected '(' after " + std::string(name)));
                }
                if (peek().kind != TokKind::String && peek().kind != TokKind::Ident) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected name argument in " + std::string(name) + "(...)"));
                }
                const std::string_view arg = advance().text;
                if (!match(TokKind::RParen)) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected ')' after " + std::string(name)));
                }
                auto str_idx = builder_.add_string(arg);
                if (!str_idx) return std::unexpected(str_idx.error());
                auto dst = builder_.alloc_temp();
                if (!dst) return dst;
                VmOp op = VmOp::GetAxis;
                if (name == "pressed") op = VmOp::GetActionPressed;
                else if (name == "just_pressed") op = VmOp::GetActionJustPressed;
                if (auto st = builder_.emit(op, *dst, 0, 0, *str_idx); !st) {
                    return std::unexpected(st.error());
                }
                return dst;
            }

            const int32_t var_reg = builder_.find_var(name);
            if (var_reg >= 0) {
                return static_cast<uint8_t>(var_reg);
            }
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Undefined identifier '" + std::string(name) + "'"));
        }

        return std::unexpected(make_error(ErrorCode::ParseError,
            "Unexpected token '" + std::string(peek().text) + "' in expression"));
    }
};

// --- Minimal Bounded JSON Parser for JSON Action Graphs ---

struct JsonValEntry;

struct JsonVal {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<JsonValEntry> obj;

    JsonVal() = default;
    ~JsonVal();
    JsonVal(const JsonVal&);
    JsonVal(JsonVal&&) noexcept;
    JsonVal& operator=(const JsonVal&);
    JsonVal& operator=(JsonVal&&) noexcept;

    [[nodiscard]] const JsonVal* find(std::string_view key) const noexcept;
};

struct JsonValEntry {
    std::string first;
    JsonVal second;
};

JsonVal::~JsonVal() = default;
JsonVal::JsonVal(const JsonVal&) = default;
JsonVal::JsonVal(JsonVal&&) noexcept = default;
JsonVal& JsonVal::operator=(const JsonVal&) = default;
JsonVal& JsonVal::operator=(JsonVal&&) noexcept = default;

const JsonVal* JsonVal::find(std::string_view key) const noexcept {
    if (type != Type::Object) return nullptr;
    for (const auto& [k, v] : obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

class JsonParser {
public:
    explicit JsonParser(std::string_view src) noexcept : src_(src) {}

    Result<JsonVal> parse_root() {
        skip_ws();
        auto val = parse_value(0);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Trailing content after JSON root object"));
        }
        return val;
    }

private:
    std::string_view src_;
    size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' ||
                src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    Result<JsonVal> parse_value(uint32_t depth) {
        if (depth >= ScriptVm::kMaxNestingDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "JSON nesting depth exceeds maximum limit"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of JSON"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return parse_string_val();
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4;
            JsonVal v; v.type = JsonVal::Type::Bool; v.b = true;
            return v;
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5;
            JsonVal v; v.type = JsonVal::Type::Bool; v.b = false;
            return v;
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4;
            return JsonVal{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            double num = 0.0;
            const char* b = src_.data() + pos_;
            const char* e = src_.data() + src_.size();
            auto res = stratum::core::from_chars_fp(b, e, num);
            if (res.ec != std::errc{} || !std::isfinite(num)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
            }
            pos_ = static_cast<size_t>(res.ptr - src_.data());
            JsonVal v; v.type = JsonVal::Type::Number; v.num = num;
            return v;
        }
        return std::unexpected(make_error(ErrorCode::ParseError,
            std::string("Unexpected JSON token '") + c + "'"));
    }

    Result<std::string> parse_raw_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected JSON string"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size() && src_[pos_] != '"') {
            char c = src_[pos_++];
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON escape"));
                }
                char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Control char in JSON string"));
            } else {
                out.push_back(c);
            }
            if (out.size() > 65536u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "JSON string too long"));
            }
        }
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON string"));
        }
        ++pos_;
        return out;
    }

    Result<JsonVal> parse_string_val() {
        auto s = parse_raw_string();
        if (!s) return std::unexpected(s.error());
        JsonVal v;
        v.type = JsonVal::Type::String;
        v.str = std::move(*s);
        return v;
    }

    Result<JsonVal> parse_array(uint32_t depth) {
        ++pos_; // '['
        JsonVal v;
        v.type = JsonVal::Type::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            auto elem = parse_value(depth);
            if (!elem) return elem;
            v.arr.push_back(std::move(*elem));
            if (v.arr.size() > 4096u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "JSON array too large"));
            }
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in JSON array"));
        }
    }

    Result<JsonVal> parse_object(uint32_t depth) {
        ++pos_; // '{'
        JsonVal v;
        v.type = JsonVal::Type::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            auto key = parse_raw_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' in JSON object"));
            }
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            v.obj.emplace_back(std::move(*key), std::move(*val));
            if (v.obj.size() > 4096u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "JSON object too large"));
            }
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in JSON object"));
        }
    }
};

Result<uint8_t> compile_json_scalar(const JsonVal* val, ProgramBuilder& builder, float default_val = 0.0f) {
    if (!val || val->type == JsonVal::Type::Null) {
        auto c = builder.add_const(default_val);
        if (!c) return std::unexpected(c.error());
        auto dst = builder.alloc_temp();
        if (!dst) return dst;
        if (auto st = builder.emit(VmOp::LoadConst, *dst, 0, 0, *c); !st) return std::unexpected(st.error());
        return dst;
    }
    if (val->type == JsonVal::Type::Number || val->type == JsonVal::Type::Bool) {
        const float f = (val->type == JsonVal::Type::Number)
                            ? static_cast<float>(val->num)
                            : (val->b ? 1.0f : 0.0f);
        auto c = builder.add_const(f);
        if (!c) return std::unexpected(c.error());
        auto dst = builder.alloc_temp();
        if (!dst) return dst;
        if (auto st = builder.emit(VmOp::LoadConst, *dst, 0, 0, *c); !st) return std::unexpected(st.error());
        return dst;
    }
    if (val->type == JsonVal::Type::String) {
        Lexer lex(val->str);
        auto toks = lex.tokenize();
        if (!toks) return std::unexpected(toks.error());
        ScriptParser parser(*toks, builder);
        return parser.compile_standalone_expr();
    }
    return std::unexpected(make_error(ErrorCode::ParseError,
        "Expected numeric or expression string in JSON action graph"));
}

Status compile_json_actions(const JsonVal& arr, ProgramBuilder& builder, uint32_t depth) {
    if (depth >= ScriptVm::kMaxNestingDepth) {
        return std::unexpected(make_error(ErrorCode::ParseError, "JSON action nesting exceeded"));
    }
    if (arr.type != JsonVal::Type::Array) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Expected JSON array of action nodes"));
    }

    for (const JsonVal& node : arr.arr) {
        if (node.type != JsonVal::Type::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Action node must be JSON object"));
        }
        builder.reset_temps();

        const JsonVal* op_v = node.find("op");
        if (!op_v || op_v->type != JsonVal::Type::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Action node missing string 'op'"));
        }
        const std::string_view op = op_v->str;

        auto emit_vec3 = [&](VmOp vm_op) -> Status {
            const JsonVal* val_arr = node.find("value");
            Result<uint8_t> rx = std::unexpected(make_error(ErrorCode::ParseError, ""));
            Result<uint8_t> ry = rx;
            Result<uint8_t> rz = rx;
            if (val_arr) {
                if (val_arr->type != JsonVal::Type::Array || val_arr->arr.size() != 3) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                        "Expected 3-element 'value' array in JSON vec3 op"));
                }
                rx = compile_json_scalar(&val_arr->arr[0], builder, 0.0f);
                if (!rx) return std::unexpected(rx.error());
                ry = compile_json_scalar(&val_arr->arr[1], builder, 0.0f);
                if (!ry) return std::unexpected(ry.error());
                rz = compile_json_scalar(&val_arr->arr[2], builder, 0.0f);
                if (!rz) return std::unexpected(rz.error());
            } else {
                rx = compile_json_scalar(node.find("x"), builder, 0.0f);
                if (!rx) return std::unexpected(rx.error());
                ry = compile_json_scalar(node.find("y"), builder, 0.0f);
                if (!ry) return std::unexpected(ry.error());
                rz = compile_json_scalar(node.find("z"), builder, 0.0f);
                if (!rz) return std::unexpected(rz.error());
            }
            if (auto st = builder.emit(vm_op, *rx, *ry, *rz); !st) return std::unexpected(st.error());
            builder.reset_temps();
            return {};
        };

        if (op == "set_pos") {
            if (auto st = emit_vec3(VmOp::SetPos); !st) return st;
        } else if (op == "add_pos") {
            if (auto st = emit_vec3(VmOp::AddPos); !st) return st;
        } else if (op == "set_vel") {
            if (auto st = emit_vec3(VmOp::SetVel); !st) return st;
        } else if (op == "add_vel") {
            if (auto st = emit_vec3(VmOp::AddVel); !st) return st;
        } else if (op == "apply_impulse") {
            if (auto st = emit_vec3(VmOp::ApplyImpulse); !st) return st;
        } else if (op == "play_sound") {
            const JsonVal* uri_v = node.find("uri");
            if (!uri_v || uri_v->type != JsonVal::Type::String) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "play_sound action missing string 'uri'"));
            }
            auto str_idx = builder.add_string(uri_v->str);
            if (!str_idx) return std::unexpected(str_idx.error());
            auto vr = compile_json_scalar(node.find("volume"), builder, 1.0f);
            if (!vr) return std::unexpected(vr.error());
            auto pr = compile_json_scalar(node.find("pitch"), builder, 1.0f);
            if (!pr) return std::unexpected(pr.error());
            if (auto st = builder.emit(VmOp::PlaySound, 0, *vr, *pr, *str_idx); !st) {
                return std::unexpected(st.error());
            }
            builder.reset_temps();
        } else if (op == "log") {
            const JsonVal* msg_v = node.find("message");
            if (!msg_v || msg_v->type != JsonVal::Type::String) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "log action missing string 'message'"));
            }
            auto str_idx = builder.add_string(msg_v->str);
            if (!str_idx) return std::unexpected(str_idx.error());
            if (auto st = builder.emit(VmOp::Log, 0, 0, 0, *str_idx); !st) {
                return std::unexpected(st.error());
            }
        } else if (op == "set") {
            const JsonVal* var_v = node.find("var");
            if (!var_v || var_v->type != JsonVal::Type::String) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "set action missing string 'var'"));
            }
            auto var_reg = builder.declare_or_get_var(var_v->str, 0.0f, false);
            if (!var_reg) return std::unexpected(var_reg.error());
            auto rhs = compile_json_scalar(node.find("value"), builder, 0.0f);
            if (!rhs) return std::unexpected(rhs.error());
            if (auto st = builder.emit(VmOp::Move, *var_reg, *rhs); !st) {
                return std::unexpected(st.error());
            }
            builder.reset_temps();
        } else if (op == "if") {
            const JsonVal* cond_v = node.find("cond");
            const JsonVal* then_v = node.find("then");
            if (!cond_v || !then_v) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "if action requires 'cond' and 'then'"));
            }
            auto cond_reg = compile_json_scalar(cond_v, builder, 0.0f);
            if (!cond_reg) return std::unexpected(cond_reg.error());
            auto jf = builder.emit(VmOp::JumpIfFalse, 0, *cond_reg, 0, 0);
            if (!jf) return std::unexpected(jf.error());
            builder.reset_temps();

            if (auto st = compile_json_actions(*then_v, builder, depth + 1); !st) return st;

            if (const JsonVal* else_v = node.find("else")) {
                auto je = builder.emit(VmOp::Jump, 0, 0, 0, 0);
                if (!je) return std::unexpected(je.error());
                builder.prog.code[*jf].imm = static_cast<uint32_t>(builder.prog.code.size());
                if (auto st = compile_json_actions(*else_v, builder, depth + 1); !st) return st;
                builder.prog.code[*je].imm = static_cast<uint32_t>(builder.prog.code.size());
            } else {
                builder.prog.code[*jf].imm = static_cast<uint32_t>(builder.prog.code.size());
            }
        } else {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "Unknown JSON action op: " + std::string(op)));
        }
    }
    return {};
}

Result<ScriptProgram> compile_json_program(std::string_view source) {
    JsonParser jp(source);
    auto root_res = jp.parse_root();
    if (!root_res) return std::unexpected(root_res.error());
    const JsonVal& root = *root_res;
    if (root.type != JsonVal::Type::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError,
            "JSON action graph root must be an object"));
    }

    ProgramBuilder builder;
    builder.prog.source_hash = fnv1a_64(source);

    if (const JsonVal* vars = root.find("vars")) {
        if (vars->type != JsonVal::Type::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'vars' must be a JSON object"));
        }
        for (const auto& [k, v] : vars->obj) {
            if (v.type != JsonVal::Type::Number) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                    "Variable '" + k + "' in 'vars' must be a number"));
            }
            auto r = builder.declare_or_get_var(k, static_cast<float>(v.num), true);
            if (!r) return std::unexpected(r.error());
        }
    }

    if (const JsonVal* init_arr = root.find("on_init")) {
        builder.prog.on_init_pc = static_cast<uint32_t>(builder.prog.code.size());
        if (auto st = compile_json_actions(*init_arr, builder, 0); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = builder.emit(VmOp::Return); !st) return std::unexpected(st.error());
    }

    const JsonVal* update_arr = root.find("on_update");
    if (!update_arr) update_arr = root.find("actions");
    if (!update_arr) update_arr = root.find("rules");
    if (update_arr) {
        builder.prog.on_update_pc = static_cast<uint32_t>(builder.prog.code.size());
        if (auto st = compile_json_actions(*update_arr, builder, 0); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = builder.emit(VmOp::Return); !st) return std::unexpected(st.error());
    }

    if (const JsonVal* actions_obj = root.find("on_action")) {
        if (actions_obj->type != JsonVal::Type::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                "'on_action' must be a JSON object mapping action names to action arrays"));
        }
        for (const auto& [act_name, act_arr] : actions_obj->obj) {
            auto str_idx = builder.add_string(act_name);
            if (!str_idx) return std::unexpected(str_idx.error());
            const uint32_t entry_pc = static_cast<uint32_t>(builder.prog.code.size());
            if (auto st = compile_json_actions(act_arr, builder, 0); !st) {
                return std::unexpected(st.error());
            }
            if (auto st = builder.emit(VmOp::Return); !st) return std::unexpected(st.error());
            builder.prog.action_hooks.push_back(VmActionHook{*str_idx, entry_pc, false});
        }
    }

    return std::move(builder.prog);
}

// --- Allocation-Free Bytecode Interpreter ---

void run_bytecode(const ScriptProgram& prog,
                  ScriptVmInstance& inst,
                  const StratumScriptHostApi& api,
                  void* host_ctx,
                  uint64_t entity,
                  float dt,
                  uint32_t entry_pc,
                  const ScriptVmExtApi* ext) noexcept {
    const uint32_t code_size = static_cast<uint32_t>(prog.code.size());
    if (entry_pc >= code_size) {
        return;
    }

    uint32_t pc = entry_pc;
    uint32_t steps = 0;
    BlueprintDebugger* dbg = ext ? ext->debugger : nullptr;
    const uint64_t sid = ext ? ext->active_script_id : 0ULL;

    while (pc < code_size && steps < ScriptVm::kMaxExecSteps) {
        if (dbg && prog.is_blueprint) {
            const uint32_t nid = prog.node_id_for_pc(pc);
            if (nid != 0u && dbg->on_vm_instruction(sid, entity, pc, nid) == BlueprintDebugAction::Pause) {
                inst.paused_pc = pc;
                inst.paused_node_id = nid;
                inst.is_paused = true;
                return;
            }
        }
        ++steps;
        const VmInstruction ins = prog.code[pc++];
        auto& r = inst.regs;
        auto& er = inst.entity_regs;
        auto& sr = inst.string_regs;
        constexpr uint32_t kMaxEnt = ScriptVmInstance::kMaxEntityRegs;
        constexpr uint32_t kMaxStr = ScriptVmInstance::kMaxStringRegs;
        auto resolve_ent = [&](uint32_t reg_or_self) noexcept -> uint64_t {
            if (reg_or_self < kMaxEnt && er[reg_or_self] != STRATUM_SCRIPT_NULL_ENTITY) {
                return er[reg_or_self];
            }
            return entity;
        };

        switch (ins.op) {
            case VmOp::Nop:
                break;
            case VmOp::Return:
                inst.is_paused = false;
                inst.paused_pc = UINT32_MAX;
                inst.paused_node_id = 0u;
                if (dbg && prog.is_blueprint) {
                    dbg->on_vm_return(sid, entity);
                }
                return;

            case VmOp::LoadConst:
                if (ins.dst < kMaxTotalRegs && ins.imm < prog.const_floats.size()) {
                    r[ins.dst] = prog.const_floats[ins.imm];
                }
                break;
            case VmOp::Move:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = r[ins.src_a];
                }
                break;

            case VmOp::Add:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = r[ins.src_a] + r[ins.src_b];
                }
                break;
            case VmOp::Sub:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = r[ins.src_a] - r[ins.src_b];
                }
                break;
            case VmOp::Mul:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = r[ins.src_a] * r[ins.src_b];
                }
                break;
            case VmOp::Div:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    const float denom = r[ins.src_b];
                    r[ins.dst] = (denom != 0.0f) ? (r[ins.src_a] / denom) : 0.0f;
                }
                break;
            case VmOp::Neg:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = -r[ins.src_a];
                }
                break;

            case VmOp::CmpEq:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] == r[ins.src_b]) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::CmpNe:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] != r[ins.src_b]) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::CmpLt:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] < r[ins.src_b]) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::CmpLe:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] <= r[ins.src_b]) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::CmpGt:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] > r[ins.src_b]) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::CmpGe:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] >= r[ins.src_b]) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::LogicalNot:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] == 0.0f) ? 1.0f : 0.0f;
                }
                break;

            case VmOp::Jump:
                pc = ins.imm;
                break;
            case VmOp::JumpIfFalse:
                if (ins.src_a < kMaxTotalRegs && r[ins.src_a] == 0.0f) {
                    pc = ins.imm;
                }
                break;

            case VmOp::LoadDt:
                if (ins.dst < kMaxTotalRegs) {
                    r[ins.dst] = dt;
                }
                break;
            case VmOp::LoadPos:
                if (ins.dst < kMaxTotalRegs) {
                    StratumVec3 p{0.0f, 0.0f, 0.0f};
                    if (api.get_position) {
                        api.get_position(host_ctx, entity, &p);
                    }
                    r[ins.dst] = (ins.imm == 0u) ? p.x : ((ins.imm == 1u) ? p.y : p.z);
                }
                break;
            case VmOp::LoadVel:
                if (ins.dst < kMaxTotalRegs) {
                    StratumVec3 v{0.0f, 0.0f, 0.0f};
                    if (api.get_velocity) {
                        api.get_velocity(host_ctx, entity, &v);
                    }
                    r[ins.dst] = (ins.imm == 0u) ? v.x : ((ins.imm == 1u) ? v.y : v.z);
                }
                break;
            case VmOp::GetActionPressed:
                if (ins.dst < kMaxTotalRegs) {
                    const char* name = prog.get_string(ins.imm);
                    r[ins.dst] = (api.is_action_pressed && api.is_action_pressed(host_ctx, name))
                                     ? 1.0f : 0.0f;
                }
                break;
            case VmOp::GetActionJustPressed:
                if (ins.dst < kMaxTotalRegs) {
                    const char* name = prog.get_string(ins.imm);
                    r[ins.dst] = (api.just_action_pressed && api.just_action_pressed(host_ctx, name))
                                     ? 1.0f : 0.0f;
                }
                break;
            case VmOp::GetAxis:
                if (ins.dst < kMaxTotalRegs) {
                    const char* name = prog.get_string(ins.imm);
                    r[ins.dst] = api.get_axis ? api.get_axis(host_ctx, name) : 0.0f;
                }
                break;

            case VmOp::SetPos:
                if (api.set_position && ins.dst < kMaxTotalRegs &&
                    ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    api.set_position(host_ctx, entity, StratumVec3{r[ins.dst], r[ins.src_a], r[ins.src_b]});
                }
                break;
            case VmOp::AddPos:
                if (api.get_position && api.set_position && ins.dst < kMaxTotalRegs &&
                    ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    StratumVec3 p{0.0f, 0.0f, 0.0f};
                    if (api.get_position(host_ctx, entity, &p)) {
                        p.x += r[ins.dst];
                        p.y += r[ins.src_a];
                        p.z += r[ins.src_b];
                        api.set_position(host_ctx, entity, p);
                    }
                }
                break;
            case VmOp::SetVel:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    const StratumVec3 target{r[ins.dst], r[ins.src_a], r[ins.src_b]};
                    if (ext && ext->set_velocity) {
                        ext->set_velocity(host_ctx, entity, target);
                    } else if (api.get_velocity && api.apply_impulse) {
                        StratumVec3 cur{0.0f, 0.0f, 0.0f};
                        api.get_velocity(host_ctx, entity, &cur);
                        api.apply_impulse(host_ctx, entity, StratumVec3{
                            target.x - cur.x, target.y - cur.y, target.z - cur.z
                        });
                    }
                }
                break;
            case VmOp::AddVel:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    const StratumVec3 dv{r[ins.dst], r[ins.src_a], r[ins.src_b]};
                    if (ext && ext->add_velocity) {
                        ext->add_velocity(host_ctx, entity, dv);
                    } else if (api.apply_impulse) {
                        api.apply_impulse(host_ctx, entity, dv);
                    }
                }
                break;
            case VmOp::ApplyImpulse:
                if (api.apply_impulse && ins.dst < kMaxTotalRegs &&
                    ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    api.apply_impulse(host_ctx, entity, StratumVec3{r[ins.dst], r[ins.src_a], r[ins.src_b]});
                }
                break;
            case VmOp::PlaySound:
                if (api.play_audio && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    api.play_audio(host_ctx, prog.get_string(ins.imm),
                                   r[ins.src_a], r[ins.src_b], false, StratumVec3{0, 0, 0});
                }
                break;
            case VmOp::Log:
                if (api.log_info) {
                    api.log_info(host_ctx, prog.get_string(ins.imm));
                }
                break;

            case VmOp::Min:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = std::min(r[ins.src_a], r[ins.src_b]);
                }
                break;
            case VmOp::Max:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = std::max(r[ins.src_a], r[ins.src_b]);
                }
                break;
            case VmOp::Abs:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = std::abs(r[ins.src_a]);
                }
                break;
            case VmOp::Sin:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = std::sin(r[ins.src_a]);
                }
                break;
            case VmOp::Cos:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = std::cos(r[ins.src_a]);
                }
                break;
            case VmOp::Floor:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs) {
                    r[ins.dst] = std::floor(r[ins.src_a]);
                }
                break;
            case VmOp::Clamp:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs &&
                    ins.src_b < kMaxTotalRegs && ins.imm < kMaxTotalRegs) {
                    const float lo = r[ins.src_b];
                    const float hi = std::max(lo, r[ins.imm]);
                    r[ins.dst] = std::clamp(r[ins.src_a], lo, hi);
                }
                break;
            case VmOp::Lerp:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs &&
                    ins.src_b < kMaxTotalRegs && ins.imm < kMaxTotalRegs) {
                    r[ins.dst] = r[ins.src_a] + (r[ins.src_b] - r[ins.src_a]) * r[ins.imm];
                }
                break;
            case VmOp::LogicalAnd:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] != 0.0f && r[ins.src_b] != 0.0f) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::LogicalOr:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = (r[ins.src_a] != 0.0f || r[ins.src_b] != 0.0f) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::LogicalXor:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    r[ins.dst] = ((r[ins.src_a] != 0.0f) != (r[ins.src_b] != 0.0f)) ? 1.0f : 0.0f;
                }
                break;
            case VmOp::Vec3Length:
                if (ins.dst < kMaxTotalRegs && static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs) {
                    const float x = r[ins.src_a], y = r[ins.src_a + 1u], z = r[ins.src_a + 2u];
                    r[ins.dst] = std::sqrt(x * x + y * y + z * z);
                }
                break;
            case VmOp::Vec3Normalize:
                if (static_cast<uint32_t>(ins.dst) + 2u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs) {
                    const float x = r[ins.src_a], y = r[ins.src_a + 1u], z = r[ins.src_a + 2u];
                    const float len = std::sqrt(x * x + y * y + z * z);
                    const float inv = (len > 1e-8f) ? (1.0f / len) : 0.0f;
                    r[ins.dst] = x * inv;
                    r[ins.dst + 1u] = y * inv;
                    r[ins.dst + 2u] = z * inv;
                }
                break;
            case VmOp::Vec3Dot:
                if (ins.dst < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_b) + 2u < kMaxTotalRegs) {
                    r[ins.dst] = r[ins.src_a] * r[ins.src_b] +
                                 r[ins.src_a + 1u] * r[ins.src_b + 1u] +
                                 r[ins.src_a + 2u] * r[ins.src_b + 2u];
                }
                break;
            case VmOp::Vec3Cross:
                if (static_cast<uint32_t>(ins.dst) + 2u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_b) + 2u < kMaxTotalRegs) {
                    const float ax = r[ins.src_a], ay = r[ins.src_a + 1u], az = r[ins.src_a + 2u];
                    const float bx = r[ins.src_b], by = r[ins.src_b + 1u], bz = r[ins.src_b + 2u];
                    r[ins.dst]      = ay * bz - az * by;
                    r[ins.dst + 1u] = az * bx - ax * bz;
                    r[ins.dst + 2u] = ax * by - ay * bx;
                }
                break;
            case VmOp::Vec3Distance:
                if (ins.dst < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_b) + 2u < kMaxTotalRegs) {
                    const float dx = r[ins.src_a] - r[ins.src_b];
                    const float dy = r[ins.src_a + 1u] - r[ins.src_b + 1u];
                    const float dz = r[ins.src_a + 2u] - r[ins.src_b + 2u];
                    r[ins.dst] = std::sqrt(dx * dx + dy * dy + dz * dz);
                }
                break;
            case VmOp::LoadEntitySelf:
                if (ins.dst < kMaxEnt) er[ins.dst] = entity;
                break;
            case VmOp::LoadEventEntity:
                if (ins.dst < kMaxEnt) er[ins.dst] = inst.last_event_entity;
                break;
            case VmOp::LoadEventFloat:
                if (ins.dst < kMaxTotalRegs) r[ins.dst] = inst.last_event_float;
                break;
            case VmOp::LoadEventString:
                if (ins.dst < kMaxStr) sr[ins.dst] = inst.last_event_str_idx;
                break;
            case VmOp::MoveEntity:
                if (ins.dst < kMaxEnt && ins.src_a < kMaxEnt) er[ins.dst] = er[ins.src_a];
                break;
            case VmOp::MoveString:
                if (ins.dst < kMaxStr && ins.src_a < kMaxStr) {
                    const uint32_t src_val = sr[ins.src_a];
                    if (src_val != UINT32_MAX && (src_val & ScriptVmInstance::kDynamicStringBase) != 0u) {
                        if (ins.dst != ins.src_a) {
                            inst.set_dynamic_string_reg(ins.dst, inst.resolve_string(prog, src_val));
                        }
                    } else {
                        sr[ins.dst] = src_val;
                    }
                }
                break;
            case VmOp::LoadStringConst:
                if (ins.dst < kMaxStr) sr[ins.dst] = ins.imm;
                break;
            case VmOp::FindEntityByName:
                if (ins.dst < kMaxEnt) {
                    er[ins.dst] = api.entity_find ? api.entity_find(host_ctx, prog.get_string(ins.imm))
                                                  : STRATUM_SCRIPT_NULL_ENTITY;
                }
                break;
            case VmOp::LoadPosEnt:
                if (static_cast<uint32_t>(ins.dst) + 2u < kMaxTotalRegs) {
                    StratumVec3 p{0.0f, 0.0f, 0.0f};
                    if (api.get_position) {
                        api.get_position(host_ctx, resolve_ent(ins.src_a), &p);
                    }
                    r[ins.dst] = p.x;
                    r[ins.dst + 1u] = p.y;
                    r[ins.dst + 2u] = p.z;
                }
                break;
            case VmOp::SetPosEnt:
                if (api.set_position && ins.dst < kMaxTotalRegs &&
                    ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    api.set_position(host_ctx, resolve_ent(ins.imm),
                                     StratumVec3{r[ins.dst], r[ins.src_a], r[ins.src_b]});
                }
                break;
            case VmOp::AddPosEnt:
                if (api.get_position && api.set_position && ins.dst < kMaxTotalRegs &&
                    ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    const uint64_t tgt = resolve_ent(ins.imm);
                    StratumVec3 p{0.0f, 0.0f, 0.0f};
                    if (api.get_position(host_ctx, tgt, &p)) {
                        p.x += r[ins.dst];
                        p.y += r[ins.src_a];
                        p.z += r[ins.src_b];
                        api.set_position(host_ctx, tgt, p);
                    }
                }
                break;
            case VmOp::LoadVelEnt:
                if (static_cast<uint32_t>(ins.dst) + 2u < kMaxTotalRegs) {
                    StratumVec3 v{0.0f, 0.0f, 0.0f};
                    if (api.get_velocity) {
                        api.get_velocity(host_ctx, resolve_ent(ins.src_a), &v);
                    }
                    r[ins.dst] = v.x;
                    r[ins.dst + 1u] = v.y;
                    r[ins.dst + 2u] = v.z;
                }
                break;
            case VmOp::SetVelEnt:
                if (ins.dst < kMaxTotalRegs && ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    const uint64_t tgt = resolve_ent(ins.imm);
                    const StratumVec3 target{r[ins.dst], r[ins.src_a], r[ins.src_b]};
                    if (ext && ext->set_velocity) {
                        ext->set_velocity(host_ctx, tgt, target);
                    } else if (api.get_velocity && api.apply_impulse) {
                        StratumVec3 cur{0.0f, 0.0f, 0.0f};
                        api.get_velocity(host_ctx, tgt, &cur);
                        api.apply_impulse(host_ctx, tgt, StratumVec3{
                            target.x - cur.x, target.y - cur.y, target.z - cur.z
                        });
                    }
                }
                break;
            case VmOp::ApplyImpulseEnt:
                if (api.apply_impulse && ins.dst < kMaxTotalRegs &&
                    ins.src_a < kMaxTotalRegs && ins.src_b < kMaxTotalRegs) {
                    api.apply_impulse(host_ctx, resolve_ent(ins.imm),
                                      StratumVec3{r[ins.dst], r[ins.src_a], r[ins.src_b]});
                }
                break;
            case VmOp::Raycast:
                if (static_cast<uint32_t>(ins.dst) + 7u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs &&
                    static_cast<uint32_t>(ins.src_b) + 2u < kMaxTotalRegs) {
                    const uint32_t md_reg = ins.imm & 0xFFu;
                    const uint32_t ent_out_reg = (ins.imm >> 8u) & 0xFFu;
                    const float max_dist = (md_reg < kMaxTotalRegs) ? r[md_reg] : 100.0f;
                    StratumVec3 pt{0.0f, 0.0f, 0.0f};
                    StratumVec3 nm{0.0f, 1.0f, 0.0f};
                    float dist = 0.0f;
                    uint64_t hit_ent = STRATUM_SCRIPT_NULL_ENTITY;
                    bool hit = false;
                    if (ext && ext->raycast) {
                        hit = ext->raycast(
                            host_ctx,
                            StratumVec3{r[ins.src_a], r[ins.src_a + 1u], r[ins.src_a + 2u]},
                            StratumVec3{r[ins.src_b], r[ins.src_b + 1u], r[ins.src_b + 2u]},
                            max_dist, &pt, &nm, &dist, &hit_ent);
                    }
                    r[ins.dst] = hit ? 1.0f : 0.0f;
                    r[ins.dst + 1u] = pt.x; r[ins.dst + 2u] = pt.y; r[ins.dst + 3u] = pt.z;
                    r[ins.dst + 4u] = nm.x; r[ins.dst + 5u] = nm.y; r[ins.dst + 6u] = nm.z;
                    r[ins.dst + 7u] = dist;
                    if (ent_out_reg < kMaxEnt) er[ent_out_reg] = hit_ent;
                }
                break;
            case VmOp::TriggerParticleBurst:
                if (ext && ext->trigger_particle_burst && ins.src_b < kMaxTotalRegs) {
                    const uint64_t tgt = (ins.src_a < kMaxEnt) ? er[ins.src_a] : STRATUM_SCRIPT_NULL_ENTITY;
                    const uint32_t count = static_cast<uint32_t>(std::max(0.0f, std::floor(r[ins.src_b])));
                    ext->trigger_particle_burst(host_ctx, tgt, prog.get_string(ins.imm), count);
                }
                break;
            case VmOp::SetAnimParam:
                if (ext && ext->set_anim_param && ins.src_b < kMaxTotalRegs) {
                    ext->set_anim_param(host_ctx, resolve_ent(ins.src_a),
                                        prog.get_string(ins.imm), ins.dst, r[ins.src_b]);
                }
                break;
            case VmOp::EmitEvent:
                if (ext && ext->emit_event) {
                    const float ev_val = (ins.src_a < kMaxTotalRegs) ? r[ins.src_a] : 0.0f;
                    const char* ev_pl = (ins.src_b < kMaxStr && sr[ins.src_b] != UINT32_MAX)
                                            ? inst.resolve_string(prog, sr[ins.src_b])
                                            : "";
                    ext->emit_event(host_ctx, entity, prog.get_string(ins.imm), ev_val, ev_pl);
                }
                break;
            case VmOp::SpawnPrefab:
                if (ext && ext->spawn_prefab && static_cast<uint32_t>(ins.src_a) + 2u < kMaxTotalRegs) {
                    const uint64_t spawned = ext->spawn_prefab(
                        host_ctx, prog.get_string(ins.imm),
                        StratumVec3{r[ins.src_a], r[ins.src_a + 1u], r[ins.src_a + 2u]});
                    if (ins.dst < kMaxEnt) er[ins.dst] = spawned;
                }
                break;
            case VmOp::LogFormatted:
                if (api.log_info) {
                    const char* base_msg = prog.get_string(ins.imm);
                    if (ins.src_a < kMaxTotalRegs || (ins.src_b < kMaxStr && sr[ins.src_b] != UINT32_MAX)) {
                        char buf[256]{};
                        const char* extra = (ins.src_b < kMaxStr && sr[ins.src_b] != UINT32_MAX)
                                                ? inst.resolve_string(prog, sr[ins.src_b])
                                                : "";
                        if (ins.src_a < kMaxTotalRegs) {
                            std::snprintf(buf, sizeof(buf), "%s [val=%.3f%s%s]",
                                          base_msg, static_cast<double>(r[ins.src_a]),
                                          extra[0] ? " " : "", extra);
                        } else {
                            std::snprintf(buf, sizeof(buf), "%s [%s]", base_msg, extra);
                        }
                        api.log_info(host_ctx, buf);
                    } else {
                        api.log_info(host_ctx, base_msg);
                    }
                }
                break;
        }
    }
}

} // namespace

Result<ScriptProgram> ScriptVm::compile(std::string_view source) {
    if (source.size() > kMaxSourceBytes) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Script source exceeds 1 MiB limit"));
    }

    if (is_blueprint_source(source)) {
        return compile_blueprint_source(source);
    }

    // Trim leading whitespace to detect JSON action graphs
    size_t first_non_ws = 0;
    while (first_non_ws < source.size() &&
           (source[first_non_ws] == ' ' || source[first_non_ws] == '\t' ||
            source[first_non_ws] == '\r' || source[first_non_ws] == '\n')) {
        ++first_non_ws;
    }

    if (first_non_ws < source.size() && source[first_non_ws] == '{') {
        return compile_json_program(source);
    }

    Lexer lexer(source);
    auto toks = lexer.tokenize();
    if (!toks) {
        return std::unexpected(toks.error());
    }

    ProgramBuilder builder;
    builder.prog.source_hash = fnv1a_64(source);
    ScriptParser parser(*toks, builder);
    if (auto st = parser.parse_program(); !st) {
        return std::unexpected(st.error());
    }
    return std::move(builder.prog);
}

Result<ScriptProgram> ScriptVm::compile_file(const std::filesystem::path& path) {
    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Script file not found: " + path.string()));
    }
    if (fsize > kMaxSourceBytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script file exceeds 1 MiB limit: " + path.string()));
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
            "Failed to open script file: " + path.string()));
    }

    std::string text;
    text.resize(static_cast<size_t>(fsize));
    if (fsize > 0) {
        ifs.read(text.data(), static_cast<std::streamsize>(fsize));
        if (!ifs) {
            return std::unexpected(make_error(ErrorCode::IoError,
                "Failed to read script file: " + path.string()));
        }
    }
    return compile(text);
}

void ScriptVm::execute_init(const ScriptProgram& prog,
                            ScriptVmInstance& inst,
                            const StratumScriptHostApi& api,
                            void* host_ctx,
                            uint64_t entity) noexcept {
    if (!inst.initialized && prog.on_init_pc != UINT32_MAX) {
        run_bytecode(prog, inst, api, host_ctx, entity, 0.0f, prog.on_init_pc, nullptr);
    }
    inst.initialized = true;
}

void ScriptVm::execute_frame(const ScriptProgram& prog,
                             ScriptVmInstance& inst,
                             const StratumScriptHostApi& api,
                             void* host_ctx,
                             uint64_t entity,
                             float dt,
                             const ScriptVmExtApi* ext) noexcept {
    if (inst.is_paused) {
        return;
    }

    if (!inst.initialized) {
        if (prog.on_init_pc != UINT32_MAX) {
            run_bytecode(prog, inst, api, host_ctx, entity, dt, prog.on_init_pc, ext);
        }
        inst.initialized = true;
        if (inst.is_paused) {
            return;
        }
    }

    if (prog.on_update_pc != UINT32_MAX) {
        run_bytecode(prog, inst, api, host_ctx, entity, dt, prog.on_update_pc, ext);
        if (inst.is_paused) {
            return;
        }
    }

    for (const VmActionHook& hook : prog.action_hooks) {
        const char* action_name = prog.get_string(hook.action_str_idx);
        const bool triggered = hook.on_hold
                                   ? (api.is_action_pressed && api.is_action_pressed(host_ctx, action_name))
                                   : (api.just_action_pressed && api.just_action_pressed(host_ctx, action_name));
        if (triggered) {
            run_bytecode(prog, inst, api, host_ctx, entity, dt, hook.entry_pc, ext);
            if (inst.is_paused) {
                return;
            }
        }
    }
}

void ScriptVm::resume_paused(const ScriptProgram& prog,
                             ScriptVmInstance& inst,
                             const StratumScriptHostApi& api,
                             void* host_ctx,
                             uint64_t entity,
                             float dt,
                             const ScriptVmExtApi* ext) noexcept {
    if (!inst.is_paused || inst.paused_pc >= prog.code.size()) {
        return;
    }
    const uint32_t pc = inst.paused_pc;
    inst.is_paused = false;
    inst.paused_pc = UINT32_MAX;
    inst.paused_node_id = 0u;
    run_bytecode(prog, inst, api, host_ctx, entity, dt, pc, ext);
}

void ScriptVm::execute_entry(const ScriptProgram& prog,
                             ScriptVmInstance& inst,
                             const StratumScriptHostApi& api,
                             void* host_ctx,
                             uint64_t entity,
                             float dt,
                             uint32_t entry_pc,
                             const ScriptVmExtApi* ext) noexcept {
    if (inst.is_paused || entry_pc >= prog.code.size()) {
        return;
    }
    run_bytecode(prog, inst, api, host_ctx, entity, dt, entry_pc, ext);
}

} // namespace stratum::scripting
