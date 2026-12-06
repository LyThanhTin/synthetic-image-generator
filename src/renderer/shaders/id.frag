#version 330 core
layout(location = 0) out uint out_instance_id;
uniform uint instance_id;
void main() {
    out_instance_id = instance_id;
}
