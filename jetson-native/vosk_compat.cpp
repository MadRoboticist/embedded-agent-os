// Two C++ functions that libvosk.so needs and that Ubuntu 18.04's libstdc++ (GCC 8) does not have:
// the default constructors of std::ostringstream and std::stringstream.
// Built by setup_speech.sh, loaded by speech.load_vosk().
#include <new>
#include <sstream>

extern "C" void _ZNSt7__cxx1119basic_ostringstreamIcSt11char_traitsIcESaIcEEC1Ev(void *p) {
    new (p) std::ostringstream(std::ios_base::out);
}

extern "C" void _ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(void *p) {
    new (p) std::stringstream(std::ios_base::in | std::ios_base::out);
}
