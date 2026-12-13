#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace uipc::geometry::detail
{
// glibc's default 128-byte additive generator, used by the Linux CUDA build
// of embedded METIS. Each partition owns its state, including nested calls.
class LinuxPartitionRandom
{
    std::array<uint32_t, 31> words{};
    unsigned front = 3, rear = 0;
public:
    void seed(uint32_t value)
    {
        int64_t word = static_cast<int32_t>(value ? value : 1);
        words[0] = static_cast<uint32_t>(word);
        for(std::size_t i=1;i<words.size();++i) {
            word=(16807*word)%2147483647;
            if(word<0) word+=2147483647;
            words[i]=static_cast<uint32_t>(word);
        }
        front=3;
        rear=0;
        for(std::size_t i=0;i<10*words.size();++i) next();
    }
    uint32_t next()
    {
        words[front]+=words[rear];
        uint32_t result=words[front]>>1;
        front=(front+1)%words.size();
        rear=(rear+1)%words.size();
        return result;
    }
};

inline thread_local LinuxPartitionRandom* partition_random = nullptr;

struct ScopedLinuxPartitionRandom
{
    LinuxPartitionRandom state;
    LinuxPartitionRandom* previous=partition_random;
    ScopedLinuxPartitionRandom() { partition_random=&state; }
    ~ScopedLinuxPartitionRandom() { partition_random=previous; }
    ScopedLinuxPartitionRandom(const ScopedLinuxPartitionRandom&)=delete;
    ScopedLinuxPartitionRandom& operator=(const ScopedLinuxPartitionRandom&)=delete;
};
}
