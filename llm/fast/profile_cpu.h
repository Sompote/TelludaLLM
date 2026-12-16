#include <mach/mach.h>

// Task-wide VM counters over CPU execution. These include background threads.
static task_events_info_data_t telluda_vm(void) {
    task_events_info_data_t vm = {0};
    mach_msg_type_number_t count = TASK_EVENTS_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t) &vm, &count) != KERN_SUCCESS) {
        vm.faults = vm.pageins = -1;
    }
    return vm;
}

// Thread zero records elapsed wall time, including the existing node barrier.
// Defer name lookup and printing until the last node has finished.
struct telluda_node_time {
    struct ggml_tensor * node;
    int64_t elapsed;
    int64_t wait;
};

static void telluda_report_nodes(const struct telluda_node_time * times, int count) {
    struct bucket {
        const char * op;
        const char * type;
        const char * name;
        int count;
        int64_t elapsed, wait;
    } groups[256] = {0};
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const struct ggml_tensor * node = times[i].node;
        const char * op = ggml_op_name(node->op);
        const char * type = "-";
        const char * name = "-";
        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            const struct ggml_tensor * w = node->src[0];
            type = ggml_type_name(w->type);
            name = w->name;
            if (!strncmp(name, "blk.", 4)) {
                const char * suffix = strchr(name + 4, '.');
                if (suffix) name = suffix + 1;
            }
            if (!*name || strchr(name, ' ')) name = "activation";
        }
        int j = 0;
        while (j < n && (groups[j].op != op || strcmp(groups[j].type, type) ||
                         strcmp(groups[j].name, name))) ++j;
        if (j == n) {
            if (n == 256) {
                fprintf(stderr, "TTRACE overflow\n");
                return;
            }
            groups[n++] = (struct bucket){op, type, name, 0, 0, 0};
        }
        groups[j].count++;
        groups[j].elapsed += times[i].elapsed;
        groups[j].wait += times[i].wait;
    }
    for (int j = 0; j < n; ++j) {
        const struct bucket * b = groups + j;
        fprintf(stderr, "TTRACE op %s %s %s %d %lld %lld\n", b->op, b->type, b->name,
                b->count, (long long)b->elapsed, (long long)b->wait);
    }
}
